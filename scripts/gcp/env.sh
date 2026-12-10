# Source before any simulation, rendering, training or evaluation on the Google Cloud VM:
#   source scripts/gcp/env.sh
# The VM has NVIDIA's compute-only driver, without the EGL part, so MuJoCo would fall back to Mesa's software
# renderer (llvmpipe): about 60 times slower, and its pixels differ from those of the recorded data. The EGL part of
# the same driver version (libnvidia-gl-580-server 580.196.07, unpacked from Ubuntu's .deb with dpkg-deb -x) lives on
# the persistent disk; this points GLVND's EGL loader at it. It must match the kernel module's version exactly.
GL_DIR=/data/cis628/nvidia-gl-580.196.07
driver=$(sed -n 's/.*Kernel Module for x86_64 *\([0-9.]*\).*/\1/p' /proc/driver/nvidia/version)
if [ "$driver" != "580.196.07" ]; then
  echo "NVIDIA driver is $driver, $GL_DIR is 580.196.07: unpack the matching libnvidia-gl package first" >&2
  return 1
fi
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export __EGL_VENDOR_LIBRARY_FILENAMES=$GL_DIR/10_nvidia.json
export LD_LIBRARY_PATH=$GL_DIR/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=/data/cis628/world-model/.venv/bin:$PATH   # .venv/bin/activate still has the Runpod path
