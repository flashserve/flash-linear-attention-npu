# Copyright (c) 2026 Tianjin University, Ltd.
# Ascend950 (A5) direct GDN forward only supports the fused chunk32 kernel.

add_sources("--npu-arch=dav-3510 --cce-auto-sync=off")
