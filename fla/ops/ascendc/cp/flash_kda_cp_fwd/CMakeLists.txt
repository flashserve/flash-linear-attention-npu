# Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
if(DEFINED ENV{SHMEM_ROOT} AND NOT "$ENV{SHMEM_ROOT}" STREQUAL "" AND
   ("ascend950" IN_LIST ASCEND_COMPUTE_UNIT OR "ascend910b" IN_LIST ASCEND_COMPUTE_UNIT OR
    "ascend910_93" IN_LIST ASCEND_COMPUTE_UNIT))
    add_subdirectory(op_host)
endif()
