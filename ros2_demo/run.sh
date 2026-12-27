#!/usr/bin/env bash
# The ROS 2 demo in one command: camera -> pose model -> trust check, shown in RViz.
#
#     bash ros2_demo/run.sh
#
# The first run installs what is missing (ROS 2 too, after asking) and downloads
# the model from the live demo.
# Extra words are passed to ROS, for example:  --ros-args -p period:=1.0
set -eo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
WEB="$HERE/../web"
RVIZ="$HERE/demo.rviz"
SITE="${SITE:-https://spacepose-demo.vercel.app}"
VENV="${VENV:-$HOME/posevenv}"
ROS_ROOT="${ROS_ROOT:-/opt/ros}"
OS_RELEASE="${OS_RELEASE:-/etc/os-release}"
say() { printf '\n== %s\n' "$*"; }
fail() { printf '\nStopped: %s\n' "$*" >&2; exit 1; }

# A virtual machine that was paused can wake up with an old clock. Updates and
# downloads are then refused, so compare it with a web server and correct it.
fix_clock() {
    local now
    now="$(/usr/bin/env python3 - <<'CLOCK' 2>/dev/null
import email.utils, time, urllib.error, urllib.request
for url in ("http://archive.ubuntu.com", "http://security.ubuntu.com", "http://github.com"):
    try:
        headers = urllib.request.urlopen(url, timeout=15).headers
    except urllib.error.HTTPError as error:
        headers = error.headers
    except Exception:
        continue
    if headers.get("Date"):
        real = email.utils.parsedate_to_datetime(headers["Date"]).timestamp()
        if abs(time.time() - real) > 300:
            print(int(real))
        break
CLOCK
)" || return 0
    [ -n "$now" ] || return 0
    echo "The clock here is wrong. Setting it (your password may be asked)."
    sudo /usr/bin/env python3 -c 'import sys, time; time.clock_settime(time.CLOCK_REALTIME, float(sys.argv[1]))' "$now"
    echo "The time is now: $(date)"
}

install_ros() {
    local codename distro answer version
    codename="$(. "$OS_RELEASE" && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")"
    case "$codename" in
        resolute) distro=lyrical ;;
        noble) distro=jazzy ;;
        jammy) distro=humble ;;
        *) fail "ROS 2 is not installed, and I only know how to install it on Ubuntu 22.04, 24.04 or 26.04." ;;
    esac
    echo "ROS 2 is not installed. I can install ROS 2 $distro (only what this demo needs)."
    echo "This also updates your other Ubuntu packages, as the ROS instructions ask."
    read -r -p "Install it now? (y/n): " answer
    case "$answer" in y*|Y*) ;; *) fail "nothing was installed." ;; esac
    command -v git >/dev/null || { sudo apt-get update && sudo apt-get install -y git; }
    sudo apt-get update
    sudo apt-get install -y software-properties-common curl
    sudo add-apt-repository -y universe
    version="$(git ls-remote --tags --refs https://github.com/ros-infrastructure/ros-apt-source | awk -F/ '{print $NF}' | sort -V | tail -n 1)"
    [ -n "$version" ] || fail "could not reach GitHub to get the ROS download address."
    curl -fL -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/$version/ros2-apt-source_$version.${codename}_all.deb"
    sudo dpkg -i /tmp/ros2-apt-source.deb
    sudo apt-get update
    sudo apt-get upgrade -y
    sudo apt-get install -y "ros-$distro-ros-base" "ros-$distro-rviz2" "ros-$distro-rqt-graph" python3-venv
}

say "1/4 Finding ROS 2"
fix_clock
if ! command -v ros2 >/dev/null; then
    ls "$ROS_ROOT"/*/setup.bash >/dev/null 2>&1 || install_ros
    setup="$(ls "$ROS_ROOT"/*/setup.bash 2>/dev/null | tail -n 1)" || true
    [ -n "$setup" ] || fail "ROS 2 did not install. Send me the lines above."
    set +e; source "$setup"; set -e
fi
PY="$(command -v python3)"
if [ -d "$ROS_ROOT" ]; then PY=/usr/bin/python3; fi   # the Python that ROS was built with
echo "ROS 2 $ROS_DISTRO"

say "2/4 Installing what is missing (the first time takes a few minutes)"
need=()
"$PY" -c 'import ensurepip' 2>/dev/null || need+=(python3-venv)
command -v curl >/dev/null || need+=(curl)
ros2 pkg prefix rviz2 >/dev/null 2>&1 || need+=("ros-$ROS_DISTRO-rviz2")
ros2 pkg prefix tf2_ros >/dev/null 2>&1 || need+=("ros-$ROS_DISTRO-tf2-ros")
if [ "${#need[@]}" -gt 0 ]; then
    echo "Ubuntu may ask for your password (nothing shows while you type it)."
    sudo apt-get update && sudo apt-get install -y "${need[@]}"
fi
if ! "$VENV/bin/python" -c 'import onnxruntime, PIL, numpy, rclpy' 2>/dev/null; then
    # keep the same numpy generation as ROS was built with
    major="$("$PY" -c 'import numpy; print(numpy.__version__.split(".")[0])' 2>/dev/null || echo 1)"
    "$PY" -m venv --system-site-packages "$VENV"
    "$VENV/bin/python" -m pip install -q onnxruntime pillow "numpy<$((major + 1))"
fi
"$VENV/bin/python" -c 'import onnxruntime, PIL, numpy, rclpy' || fail "the Python packages did not install."

say "3/4 Getting the model and the sample frames"
mkdir -p "$WEB/frames"
get() {   # download once; a half-finished file is never kept
    [ -s "$WEB/$1" ] && return 0
    curl -fL --retry 3 "${@:2}" "$SITE/$1" -o "$WEB/$1.part" && mv "$WEB/$1.part" "$WEB/$1" \
        || fail "could not download $SITE/$1"
}
get config.json -sS
get model.onnx --progress-bar
for name in $("$PY" -c 'import json, sys; print(*[f["name"] for f in json.load(open(sys.argv[1]))["frames"]])' "$WEB/config.json"); do
    get "frames/$name.png" -sS
done
echo "Ready."

say "4/4 Starting RViz and the three nodes. Press Ctrl+C here to stop."
# RViz settings, with the view placed behind the camera and aimed at the satellite
"$PY" - "$WEB/config.json" "$RVIZ" <<'PY'
import json, sys
frames = json.load(open(sys.argv[1]))["frames"]
mean = [sum(f["t"][i] for f in frames) / len(frames) for i in range(3)]
x, y, z = mean[2], -mean[0], -mean[1]          # camera axes -> forward, left, up
distance = max(5.0, 0.9 * x)
open(sys.argv[2], "w").write(f"""Panels:
  - Class: rviz_common/Displays
    Name: Displays
Visualization Manager:
  Class: ""
  Displays:
    - Class: rviz_default_plugins/MarkerArray
      Name: Pose arrows
      Enabled: true
      Topic:
        Value: /pose/markers
        Depth: 5
    - Class: rviz_default_plugins/Image
      Name: Camera image
      Enabled: true
      Topic:
        Value: /camera/image
        Depth: 5
  Global Options:
    Fixed Frame: world
    Background Color: 12; 18; 36
    Frame Rate: 30
  Tools:
    - Class: rviz_default_plugins/MoveCamera
  Views:
    Current:
      Class: rviz_default_plugins/Orbit
      Name: Current View
      Distance: {distance:.2f}
      Focal Point:
        X: {x:.2f}
        Y: {y:.2f}
        Z: {z:.2f}
      Pitch: 0.2
      Yaw: 3.14159
Window Geometry:
  Width: 1200
  Height: 750
""")
PY

# A virtual machine has no real graphics card, so let RViz draw in software
if systemd-detect-virt -q 2>/dev/null; then export LIBGL_ALWAYS_SOFTWARE=1; fi
[ -n "$DISPLAY" ] || fail "there is no screen here. Run this in the Terminal inside the Ubuntu desktop."
export QT_QPA_PLATFORM=xcb

pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
# tells RViz how the camera sits in the world (x right, y down, z forward)
"$(ros2 pkg prefix tf2_ros)/lib/tf2_ros/static_transform_publisher" \
    --qx -0.5 --qy 0.5 --qz -0.5 --qw 0.5 --frame-id world --child-frame-id camera >/dev/null 2>&1 &
pids+=($!)
rviz2 -d "$RVIZ" >"$HERE/rviz.log" 2>&1 &
pids+=($!)
sleep 6
kill -0 "${pids[1]}" 2>/dev/null || { tail -n 15 "$HERE/rviz.log"; fail "RViz closed. Send me the lines above."; }
"$VENV/bin/python" "$HERE/demo_nodes.py" "$@"
