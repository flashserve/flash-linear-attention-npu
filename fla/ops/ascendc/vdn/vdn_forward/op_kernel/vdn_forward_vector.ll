; Atlas A2 vector routines lowered from Triton to LLVM IR and linked at build time.
; These routines share private wrappers for the Ascend vector meta-op library.
; Ascend C links the routines into the VDN forward kernel at build time.
source_filename = "vdn_forward_vector.ll"

declare dso_local void @_mlir_ciface_arange_1d_int32_t(ptr, i64, i64) #0
declare dso_local void @_mlir_ciface_vadds_vs_1d_int32_t(ptr, i32, ptr, ptr) #0
declare dso_local void @_mlir_ciface_load_gm_to_ubuf_2d_float(ptr, ptr, i32, float, i64) #0
declare dso_local void @_mlir_ciface_broadcast_last_axis_align_2d_int32_t(ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_broadcast_first_axis_align_2d_int32_t(ptr, ptr) #0
declare dso_local void @_mlir_ciface_vcmp_eq_1d_int32_t(ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vcast_bool_to_float_1d_with_temp(ptr, ptr, ptr, i32) #0
declare dso_local void @_mlir_ciface_transpose_2d_with_last_axis_float(ptr, ptr) #0
declare dso_local void @_mlir_ciface_vadd_1d_float(ptr, ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vmuls_vs_1d_float(ptr, float, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vadds_vs_1d_float(ptr, float, ptr, ptr) #0
declare dso_local void @_mlir_ciface_store_ubuf_to_gm_2d_float(ptr, ptr, i32) #0
declare i64 @llvm.hivm.GET.BLOCK.IDX() #2
declare void @llvm.hivm.BARRIER(i64) #3
declare void @llvm.hivm.SET.FLAG.IMM(i64, i64, i64) #4
declare void @llvm.hivm.WAIT.FLAG.IMM(i64, i64, i64) #4
declare i64 @llvm.hivm.GET.CTRL() #3
declare i64 @llvm.hivm.SBITSET0(i64, i64) #2
declare void @llvm.hivm.SET.CTRL(i64) #3
declare void @llvm.hivm.WAIT.FLAG.REG(i64, i64, i64) #4
declare void @llvm.hivm.SET.FLAG.REG(i64, i64, i64) #4
declare dso_local void @_mlir_ciface_broadcast_scalar_float_to_1d(float, ptr) #0
declare dso_local void @_mlir_ciface_broadcast_scalar_int32_t_to_1d(i32, ptr) #0
declare dso_local void @_mlir_ciface_vcmp_eq_1d_float(ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vnot_1d_bool(ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_broadcast_scalar_bfloat16_t_to_1d(bfloat, ptr) #0
declare dso_local void @_mlir_ciface_load_gm_to_ubuf_1d_bfloat16_t(ptr, ptr, i32, bfloat, i64) #0
declare dso_local void @_mlir_ciface_vcast_bfloat16_t_to_float_1d_with_mode(ptr, ptr, i32) #0
declare dso_local void @_mlir_ciface_vmul_2d_float(ptr, ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vcast_float_to_bfloat16_t_1d_with_mode(ptr, ptr, i32) #0
declare dso_local void @_mlir_ciface_vexp_1d_float(ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vdiv_1d_float(ptr, ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vshrs_vs_1d_int32_t(ptr, i32, ptr) #0
declare dso_local void @_mlir_ciface_vand_1d_int32_t(ptr, ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vadd_1d_int32_t(ptr, ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vmul_1d_float(ptr, ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_enablevc_reduce_sum_ar_float(ptr, ptr, ptr, float) #0
declare dso_local void @_mlir_ciface_vsqrt_1d_float(ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vmaxs_vs_1d_float(ptr, float, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vsel_sv_1d_float(ptr, float, ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vsel_vv_1d_bool_float(ptr, ptr, ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_vdiv_2d_float(ptr, ptr, ptr, ptr) #0
declare dso_local void @_mlir_ciface_store_ubuf_to_gm_1d_bfloat16_t(ptr, ptr, i32) #0
declare dso_local void @_mlir_ciface_load_gm_to_ubuf_2d_bfloat16_t(ptr, ptr, i32, bfloat, i64) #0

define private void @arange_1d_int32_t(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6) #0 {
  %8 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %9 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %8, ptr addrspace(6) %1, 1
  %10 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %9, i64 %2, 2
  %11 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %10, i64 %3, 3, 0
  %12 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %11, i64 %4, 4, 0
  %13 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %12, ptr %13, align 8
  call void @_mlir_ciface_arange_1d_int32_t(ptr %13, i64 %5, i64 %6)
  ret void
}

define private void @vadds_vs_1d_int32_t(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, i32 %5, ptr addrspace(6) %6, ptr addrspace(6) %7, i64 %8, i64 %9, i64 %10, ptr addrspace(6) %11, ptr addrspace(6) %12, i64 %13, i64 %14, i64 %15) #0 {
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %17, ptr addrspace(6) %1, 1
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, i64 %2, 2
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %3, 3, 0
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, i64 %4, 4, 0
  %22 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, ptr %22, align 8
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %6, 0
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, ptr addrspace(6) %7, 1
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %8, 2
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, i64 %9, 3, 0
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %26, i64 %10, 4, 0
  %28 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %27, ptr %28, align 8
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %11, 0
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, ptr addrspace(6) %12, 1
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %13, 2
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, i64 %14, 3, 0
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %32, i64 %15, 4, 0
  %34 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %33, ptr %34, align 8
  call void @_mlir_ciface_vadds_vs_1d_int32_t(ptr %22, i32 %5, ptr %28, ptr %34)
  ret void
}

define private void @load_gm_to_ubuf_2d_float(ptr addrspace(1) %0, ptr addrspace(1) %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr addrspace(6) %7, ptr addrspace(6) %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, i32 %14, float %15, i64 %16) #0 {
  %18 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(1) %0, 0
  %19 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %18, ptr addrspace(1) %1, 1
  %20 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %19, i64 %2, 2
  %21 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %20, i64 %3, 3, 0
  %22 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %21, i64 %5, 4, 0
  %23 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %22, i64 %4, 3, 1
  %24 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %23, i64 %6, 4, 1
  %25 = alloca { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %24, ptr %25, align 8
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %7, 0
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %26, ptr addrspace(6) %8, 1
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %27, i64 %9, 2
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %28, i64 %10, 3, 0
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %29, i64 %12, 4, 0
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %30, i64 %11, 3, 1
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %31, i64 %13, 4, 1
  %33 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %32, ptr %33, align 8
  call void @_mlir_ciface_load_gm_to_ubuf_2d_float(ptr %25, ptr %33, i32 %14, float %15, i64 %16)
  ret void
}

define private void @broadcast_last_axis_align_2d_int32_t(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr addrspace(6) %7, ptr addrspace(6) %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr addrspace(6) %14, ptr addrspace(6) %15, i64 %16, i64 %17, i64 %18) #0 {
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %0, 0
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %20, ptr addrspace(6) %1, 1
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %21, i64 %2, 2
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %22, i64 %3, 3, 0
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %23, i64 %5, 4, 0
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %24, i64 %4, 3, 1
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %25, i64 %6, 4, 1
  %27 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %26, ptr %27, align 8
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %7, 0
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %28, ptr addrspace(6) %8, 1
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %29, i64 %9, 2
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %30, i64 %10, 3, 0
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %31, i64 %12, 4, 0
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %32, i64 %11, 3, 1
  %34 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %33, i64 %13, 4, 1
  %35 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %34, ptr %35, align 8
  %36 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %14, 0
  %37 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %36, ptr addrspace(6) %15, 1
  %38 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %37, i64 %16, 2
  %39 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %38, i64 %17, 3, 0
  %40 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %39, i64 %18, 4, 0
  %41 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %40, ptr %41, align 8
  call void @_mlir_ciface_broadcast_last_axis_align_2d_int32_t(ptr %27, ptr %35, ptr %41)
  ret void
}

define private void @broadcast_first_axis_align_2d_int32_t(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr addrspace(6) %7, ptr addrspace(6) %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13) #0 {
  %15 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %0, 0
  %16 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %15, ptr addrspace(6) %1, 1
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %16, i64 %2, 2
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %17, i64 %3, 3, 0
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %18, i64 %5, 4, 0
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %19, i64 %4, 3, 1
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %20, i64 %6, 4, 1
  %22 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %21, ptr %22, align 8
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %7, 0
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %23, ptr addrspace(6) %8, 1
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %24, i64 %9, 2
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %25, i64 %10, 3, 0
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %26, i64 %12, 4, 0
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %27, i64 %11, 3, 1
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %28, i64 %13, 4, 1
  %30 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %29, ptr %30, align 8
  call void @_mlir_ciface_broadcast_first_axis_align_2d_int32_t(ptr %22, ptr %30)
  ret void
}

define private void @vcmp_eq_1d_int32_t(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, ptr addrspace(6) %10, ptr addrspace(6) %11, i64 %12, i64 %13, i64 %14) #0 {
  %16 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %16, ptr addrspace(6) %1, 1
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %17, i64 %2, 2
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, i64 %3, 3, 0
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %4, 4, 0
  %21 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, ptr %21, align 8
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, ptr addrspace(6) %6, 1
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, i64 %7, 2
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %8, 3, 0
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, i64 %9, 4, 0
  %27 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %26, ptr %27, align 8
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %10, 0
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %28, ptr addrspace(6) %11, 1
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, i64 %12, 2
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %13, 3, 0
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, i64 %14, 4, 0
  %33 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %32, ptr %33, align 8
  call void @_mlir_ciface_vcmp_eq_1d_int32_t(ptr %21, ptr %27, ptr %33)
  ret void
}

define private void @vcast_bool_to_float_1d_with_temp(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, ptr addrspace(6) %10, ptr addrspace(6) %11, i64 %12, i64 %13, i64 %14, i32 %15) #0 {
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %17, ptr addrspace(6) %1, 1
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, i64 %2, 2
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %3, 3, 0
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, i64 %4, 4, 0
  %22 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, ptr %22, align 8
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, ptr addrspace(6) %6, 1
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %7, 2
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, i64 %8, 3, 0
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %26, i64 %9, 4, 0
  %28 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %27, ptr %28, align 8
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %10, 0
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, ptr addrspace(6) %11, 1
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %12, 2
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, i64 %13, 3, 0
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %32, i64 %14, 4, 0
  %34 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %33, ptr %34, align 8
  call void @_mlir_ciface_vcast_bool_to_float_1d_with_temp(ptr %22, ptr %28, ptr %34, i32 %15)
  ret void
}

define private void @transpose_2d_with_last_axis_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr addrspace(6) %7, ptr addrspace(6) %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13) #0 {
  %15 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %0, 0
  %16 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %15, ptr addrspace(6) %1, 1
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %16, i64 %2, 2
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %17, i64 %3, 3, 0
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %18, i64 %5, 4, 0
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %19, i64 %4, 3, 1
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %20, i64 %6, 4, 1
  %22 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %21, ptr %22, align 8
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %7, 0
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %23, ptr addrspace(6) %8, 1
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %24, i64 %9, 2
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %25, i64 %10, 3, 0
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %26, i64 %12, 4, 0
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %27, i64 %11, 3, 1
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %28, i64 %13, 4, 1
  %30 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %29, ptr %30, align 8
  call void @_mlir_ciface_transpose_2d_with_last_axis_float(ptr %22, ptr %30)
  ret void
}

define private void @vadd_1d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, ptr addrspace(6) %10, ptr addrspace(6) %11, i64 %12, i64 %13, i64 %14, ptr addrspace(6) %15, ptr addrspace(6) %16, i64 %17, i64 %18, i64 %19) #0 {
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, ptr addrspace(6) %1, 1
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, i64 %2, 2
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, i64 %3, 3, 0
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %4, 4, 0
  %26 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, ptr %26, align 8
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %27, ptr addrspace(6) %6, 1
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %28, i64 %7, 2
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, i64 %8, 3, 0
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %9, 4, 0
  %32 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, ptr %32, align 8
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %10, 0
  %34 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %33, ptr addrspace(6) %11, 1
  %35 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %34, i64 %12, 2
  %36 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %35, i64 %13, 3, 0
  %37 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %36, i64 %14, 4, 0
  %38 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %37, ptr %38, align 8
  %39 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %15, 0
  %40 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %39, ptr addrspace(6) %16, 1
  %41 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %40, i64 %17, 2
  %42 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %41, i64 %18, 3, 0
  %43 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %42, i64 %19, 4, 0
  %44 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %43, ptr %44, align 8
  call void @_mlir_ciface_vadd_1d_float(ptr %26, ptr %32, ptr %38, ptr %44)
  ret void
}

define private void @vmuls_vs_1d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, float %5, ptr addrspace(6) %6, ptr addrspace(6) %7, i64 %8, i64 %9, i64 %10, ptr addrspace(6) %11, ptr addrspace(6) %12, i64 %13, i64 %14, i64 %15) #0 {
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %17, ptr addrspace(6) %1, 1
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, i64 %2, 2
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %3, 3, 0
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, i64 %4, 4, 0
  %22 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, ptr %22, align 8
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %6, 0
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, ptr addrspace(6) %7, 1
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %8, 2
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, i64 %9, 3, 0
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %26, i64 %10, 4, 0
  %28 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %27, ptr %28, align 8
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %11, 0
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, ptr addrspace(6) %12, 1
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %13, 2
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, i64 %14, 3, 0
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %32, i64 %15, 4, 0
  %34 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %33, ptr %34, align 8
  call void @_mlir_ciface_vmuls_vs_1d_float(ptr %22, float %5, ptr %28, ptr %34)
  ret void
}

define private void @vadds_vs_1d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, float %5, ptr addrspace(6) %6, ptr addrspace(6) %7, i64 %8, i64 %9, i64 %10, ptr addrspace(6) %11, ptr addrspace(6) %12, i64 %13, i64 %14, i64 %15) #0 {
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %17, ptr addrspace(6) %1, 1
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, i64 %2, 2
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %3, 3, 0
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, i64 %4, 4, 0
  %22 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, ptr %22, align 8
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %6, 0
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, ptr addrspace(6) %7, 1
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %8, 2
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, i64 %9, 3, 0
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %26, i64 %10, 4, 0
  %28 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %27, ptr %28, align 8
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %11, 0
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, ptr addrspace(6) %12, 1
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %13, 2
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, i64 %14, 3, 0
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %32, i64 %15, 4, 0
  %34 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %33, ptr %34, align 8
  call void @_mlir_ciface_vadds_vs_1d_float(ptr %22, float %5, ptr %28, ptr %34)
  ret void
}

define private void @store_ubuf_to_gm_2d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr addrspace(1) %7, ptr addrspace(1) %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, i32 %14) #0 {
  %16 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %0, 0
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %16, ptr addrspace(6) %1, 1
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %17, i64 %2, 2
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %18, i64 %3, 3, 0
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %19, i64 %5, 4, 0
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %20, i64 %4, 3, 1
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %21, i64 %6, 4, 1
  %23 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %22, ptr %23, align 8
  %24 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(1) %7, 0
  %25 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %24, ptr addrspace(1) %8, 1
  %26 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %25, i64 %9, 2
  %27 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %26, i64 %10, 3, 0
  %28 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %27, i64 %12, 4, 0
  %29 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %28, i64 %11, 3, 1
  %30 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %29, i64 %13, 4, 1
  %31 = alloca { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %30, ptr %31, align 8
  call void @_mlir_ciface_store_ubuf_to_gm_2d_float(ptr %23, ptr %31, i32 %14)
  ret void
}

define private void @broadcast_scalar_float_to_1d(float %0, ptr addrspace(6) %1, ptr addrspace(6) %2, i64 %3, i64 %4, i64 %5) #0 {
  %7 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %1, 0
  %8 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %7, ptr addrspace(6) %2, 1
  %9 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %8, i64 %3, 2
  %10 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %9, i64 %4, 3, 0
  %11 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %10, i64 %5, 4, 0
  %12 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %11, ptr %12, align 8
  call void @_mlir_ciface_broadcast_scalar_float_to_1d(float %0, ptr %12)
  ret void
}

define private void @broadcast_scalar_int32_t_to_1d(i32 %0, ptr addrspace(6) %1, ptr addrspace(6) %2, i64 %3, i64 %4, i64 %5) #0 {
  %7 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %1, 0
  %8 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %7, ptr addrspace(6) %2, 1
  %9 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %8, i64 %3, 2
  %10 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %9, i64 %4, 3, 0
  %11 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %10, i64 %5, 4, 0
  %12 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %11, ptr %12, align 8
  call void @_mlir_ciface_broadcast_scalar_int32_t_to_1d(i32 %0, ptr %12)
  ret void
}

define private void @vcmp_eq_1d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, ptr addrspace(6) %10, ptr addrspace(6) %11, i64 %12, i64 %13, i64 %14) #0 {
  %16 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %16, ptr addrspace(6) %1, 1
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %17, i64 %2, 2
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, i64 %3, 3, 0
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %4, 4, 0
  %21 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, ptr %21, align 8
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, ptr addrspace(6) %6, 1
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, i64 %7, 2
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %8, 3, 0
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, i64 %9, 4, 0
  %27 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %26, ptr %27, align 8
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %10, 0
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %28, ptr addrspace(6) %11, 1
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, i64 %12, 2
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %13, 3, 0
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, i64 %14, 4, 0
  %33 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %32, ptr %33, align 8
  call void @_mlir_ciface_vcmp_eq_1d_float(ptr %21, ptr %27, ptr %33)
  ret void
}

define private void @vnot_1d_bool(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, ptr addrspace(6) %10, ptr addrspace(6) %11, i64 %12, i64 %13, i64 %14) #0 {
  %16 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %16, ptr addrspace(6) %1, 1
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %17, i64 %2, 2
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, i64 %3, 3, 0
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %4, 4, 0
  %21 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, ptr %21, align 8
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, ptr addrspace(6) %6, 1
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, i64 %7, 2
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %8, 3, 0
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, i64 %9, 4, 0
  %27 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %26, ptr %27, align 8
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %10, 0
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %28, ptr addrspace(6) %11, 1
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, i64 %12, 2
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %13, 3, 0
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, i64 %14, 4, 0
  %33 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %32, ptr %33, align 8
  call void @_mlir_ciface_vnot_1d_bool(ptr %21, ptr %27, ptr %33)
  ret void
}

define private void @broadcast_scalar_bfloat16_t_to_1d(bfloat %0, ptr addrspace(6) %1, ptr addrspace(6) %2, i64 %3, i64 %4, i64 %5) #0 {
  %7 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %1, 0
  %8 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %7, ptr addrspace(6) %2, 1
  %9 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %8, i64 %3, 2
  %10 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %9, i64 %4, 3, 0
  %11 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %10, i64 %5, 4, 0
  %12 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %11, ptr %12, align 8
  call void @_mlir_ciface_broadcast_scalar_bfloat16_t_to_1d(bfloat %0, ptr %12)
  ret void
}

define private void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %0, ptr addrspace(1) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, i32 %10, bfloat %11, i64 %12) #0 {
  %14 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(1) %0, 0
  %15 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] } %14, ptr addrspace(1) %1, 1
  %16 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] } %15, i64 %2, 2
  %17 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] } %16, i64 %3, 3, 0
  %18 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] } %17, i64 %4, 4, 0
  %19 = alloca { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] } %18, ptr %19, align 8
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, ptr addrspace(6) %6, 1
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, i64 %7, 2
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, i64 %8, 3, 0
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, i64 %9, 4, 0
  %25 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, ptr %25, align 8
  call void @_mlir_ciface_load_gm_to_ubuf_1d_bfloat16_t(ptr %19, ptr %25, i32 %10, bfloat %11, i64 %12)
  ret void
}

define private void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, i32 %10) #0 {
  %12 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %13 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %12, ptr addrspace(6) %1, 1
  %14 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %13, i64 %2, 2
  %15 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %14, i64 %3, 3, 0
  %16 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %15, i64 %4, 4, 0
  %17 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %16, ptr %17, align 8
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, ptr addrspace(6) %6, 1
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %7, 2
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, i64 %8, 3, 0
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, i64 %9, 4, 0
  %23 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, ptr %23, align 8
  call void @_mlir_ciface_vcast_bfloat16_t_to_float_1d_with_mode(ptr %17, ptr %23, i32 %10)
  ret void
}

define private void @vmul_2d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr addrspace(6) %7, ptr addrspace(6) %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr addrspace(6) %14, ptr addrspace(6) %15, i64 %16, i64 %17, i64 %18, i64 %19, i64 %20, ptr addrspace(6) %21, ptr addrspace(6) %22, i64 %23, i64 %24, i64 %25) #0 {
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %0, 0
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %27, ptr addrspace(6) %1, 1
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %28, i64 %2, 2
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %29, i64 %3, 3, 0
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %30, i64 %5, 4, 0
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %31, i64 %4, 3, 1
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %32, i64 %6, 4, 1
  %34 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %33, ptr %34, align 8
  %35 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %7, 0
  %36 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %35, ptr addrspace(6) %8, 1
  %37 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %36, i64 %9, 2
  %38 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %37, i64 %10, 3, 0
  %39 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %38, i64 %12, 4, 0
  %40 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %39, i64 %11, 3, 1
  %41 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %40, i64 %13, 4, 1
  %42 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %41, ptr %42, align 8
  %43 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %14, 0
  %44 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %43, ptr addrspace(6) %15, 1
  %45 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %44, i64 %16, 2
  %46 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %45, i64 %17, 3, 0
  %47 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %46, i64 %19, 4, 0
  %48 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %47, i64 %18, 3, 1
  %49 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %48, i64 %20, 4, 1
  %50 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %49, ptr %50, align 8
  %51 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %21, 0
  %52 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %51, ptr addrspace(6) %22, 1
  %53 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %52, i64 %23, 2
  %54 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %53, i64 %24, 3, 0
  %55 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %54, i64 %25, 4, 0
  %56 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %55, ptr %56, align 8
  call void @_mlir_ciface_vmul_2d_float(ptr %34, ptr %42, ptr %50, ptr %56)
  ret void
}

define private void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, i32 %10) #0 {
  %12 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %13 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %12, ptr addrspace(6) %1, 1
  %14 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %13, i64 %2, 2
  %15 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %14, i64 %3, 3, 0
  %16 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %15, i64 %4, 4, 0
  %17 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %16, ptr %17, align 8
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, ptr addrspace(6) %6, 1
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %7, 2
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, i64 %8, 3, 0
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, i64 %9, 4, 0
  %23 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, ptr %23, align 8
  call void @_mlir_ciface_vcast_float_to_bfloat16_t_1d_with_mode(ptr %17, ptr %23, i32 %10)
  ret void
}

define private void @vexp_1d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, ptr addrspace(6) %10, ptr addrspace(6) %11, i64 %12, i64 %13, i64 %14) #0 {
  %16 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %16, ptr addrspace(6) %1, 1
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %17, i64 %2, 2
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, i64 %3, 3, 0
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %4, 4, 0
  %21 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, ptr %21, align 8
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, ptr addrspace(6) %6, 1
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, i64 %7, 2
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %8, 3, 0
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, i64 %9, 4, 0
  %27 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %26, ptr %27, align 8
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %10, 0
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %28, ptr addrspace(6) %11, 1
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, i64 %12, 2
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %13, 3, 0
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, i64 %14, 4, 0
  %33 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %32, ptr %33, align 8
  call void @_mlir_ciface_vexp_1d_float(ptr %21, ptr %27, ptr %33)
  ret void
}

define private void @vdiv_1d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, ptr addrspace(6) %10, ptr addrspace(6) %11, i64 %12, i64 %13, i64 %14, ptr addrspace(6) %15, ptr addrspace(6) %16, i64 %17, i64 %18, i64 %19) #0 {
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, ptr addrspace(6) %1, 1
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, i64 %2, 2
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, i64 %3, 3, 0
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %4, 4, 0
  %26 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, ptr %26, align 8
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %27, ptr addrspace(6) %6, 1
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %28, i64 %7, 2
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, i64 %8, 3, 0
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %9, 4, 0
  %32 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, ptr %32, align 8
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %10, 0
  %34 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %33, ptr addrspace(6) %11, 1
  %35 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %34, i64 %12, 2
  %36 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %35, i64 %13, 3, 0
  %37 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %36, i64 %14, 4, 0
  %38 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %37, ptr %38, align 8
  %39 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %15, 0
  %40 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %39, ptr addrspace(6) %16, 1
  %41 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %40, i64 %17, 2
  %42 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %41, i64 %18, 3, 0
  %43 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %42, i64 %19, 4, 0
  %44 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %43, ptr %44, align 8
  call void @_mlir_ciface_vdiv_1d_float(ptr %26, ptr %32, ptr %38, ptr %44)
  ret void
}

define private void @vshrs_vs_1d_int32_t(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, i32 %5, ptr addrspace(6) %6, ptr addrspace(6) %7, i64 %8, i64 %9, i64 %10) #0 {
  %12 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %13 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %12, ptr addrspace(6) %1, 1
  %14 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %13, i64 %2, 2
  %15 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %14, i64 %3, 3, 0
  %16 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %15, i64 %4, 4, 0
  %17 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %16, ptr %17, align 8
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %6, 0
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, ptr addrspace(6) %7, 1
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %8, 2
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, i64 %9, 3, 0
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, i64 %10, 4, 0
  %23 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, ptr %23, align 8
  call void @_mlir_ciface_vshrs_vs_1d_int32_t(ptr %17, i32 %5, ptr %23)
  ret void
}

define private void @vand_1d_int32_t(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, ptr addrspace(6) %10, ptr addrspace(6) %11, i64 %12, i64 %13, i64 %14, ptr addrspace(6) %15, ptr addrspace(6) %16, i64 %17, i64 %18, i64 %19) #0 {
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, ptr addrspace(6) %1, 1
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, i64 %2, 2
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, i64 %3, 3, 0
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %4, 4, 0
  %26 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, ptr %26, align 8
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %27, ptr addrspace(6) %6, 1
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %28, i64 %7, 2
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, i64 %8, 3, 0
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %9, 4, 0
  %32 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, ptr %32, align 8
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %10, 0
  %34 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %33, ptr addrspace(6) %11, 1
  %35 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %34, i64 %12, 2
  %36 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %35, i64 %13, 3, 0
  %37 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %36, i64 %14, 4, 0
  %38 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %37, ptr %38, align 8
  %39 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %15, 0
  %40 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %39, ptr addrspace(6) %16, 1
  %41 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %40, i64 %17, 2
  %42 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %41, i64 %18, 3, 0
  %43 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %42, i64 %19, 4, 0
  %44 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %43, ptr %44, align 8
  call void @_mlir_ciface_vand_1d_int32_t(ptr %26, ptr %32, ptr %38, ptr %44)
  ret void
}

define private void @vadd_1d_int32_t(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, ptr addrspace(6) %10, ptr addrspace(6) %11, i64 %12, i64 %13, i64 %14, ptr addrspace(6) %15, ptr addrspace(6) %16, i64 %17, i64 %18, i64 %19) #0 {
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, ptr addrspace(6) %1, 1
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, i64 %2, 2
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, i64 %3, 3, 0
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %4, 4, 0
  %26 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, ptr %26, align 8
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %27, ptr addrspace(6) %6, 1
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %28, i64 %7, 2
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, i64 %8, 3, 0
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %9, 4, 0
  %32 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, ptr %32, align 8
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %10, 0
  %34 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %33, ptr addrspace(6) %11, 1
  %35 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %34, i64 %12, 2
  %36 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %35, i64 %13, 3, 0
  %37 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %36, i64 %14, 4, 0
  %38 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %37, ptr %38, align 8
  %39 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %15, 0
  %40 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %39, ptr addrspace(6) %16, 1
  %41 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %40, i64 %17, 2
  %42 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %41, i64 %18, 3, 0
  %43 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %42, i64 %19, 4, 0
  %44 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %43, ptr %44, align 8
  call void @_mlir_ciface_vadd_1d_int32_t(ptr %26, ptr %32, ptr %38, ptr %44)
  ret void
}

define private void @vmul_1d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, ptr addrspace(6) %10, ptr addrspace(6) %11, i64 %12, i64 %13, i64 %14, ptr addrspace(6) %15, ptr addrspace(6) %16, i64 %17, i64 %18, i64 %19) #0 {
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, ptr addrspace(6) %1, 1
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, i64 %2, 2
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, i64 %3, 3, 0
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %4, 4, 0
  %26 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, ptr %26, align 8
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %27, ptr addrspace(6) %6, 1
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %28, i64 %7, 2
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, i64 %8, 3, 0
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %9, 4, 0
  %32 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, ptr %32, align 8
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %10, 0
  %34 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %33, ptr addrspace(6) %11, 1
  %35 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %34, i64 %12, 2
  %36 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %35, i64 %13, 3, 0
  %37 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %36, i64 %14, 4, 0
  %38 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %37, ptr %38, align 8
  %39 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %15, 0
  %40 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %39, ptr addrspace(6) %16, 1
  %41 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %40, i64 %17, 2
  %42 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %41, i64 %18, 3, 0
  %43 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %42, i64 %19, 4, 0
  %44 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %43, ptr %44, align 8
  call void @_mlir_ciface_vmul_1d_float(ptr %26, ptr %32, ptr %38, ptr %44)
  ret void
}

define private void @enablevc_reduce_sum_ar_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr addrspace(6) %7, ptr addrspace(6) %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr addrspace(6) %14, ptr addrspace(6) %15, i64 %16, i64 %17, i64 %18, float %19) #0 {
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %0, 0
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %21, ptr addrspace(6) %1, 1
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %22, i64 %2, 2
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %23, i64 %3, 3, 0
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %24, i64 %5, 4, 0
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %25, i64 %4, 3, 1
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %26, i64 %6, 4, 1
  %28 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %27, ptr %28, align 8
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %7, 0
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %29, ptr addrspace(6) %8, 1
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %30, i64 %9, 2
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %31, i64 %10, 3, 0
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %32, i64 %12, 4, 0
  %34 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %33, i64 %11, 3, 1
  %35 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %34, i64 %13, 4, 1
  %36 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %35, ptr %36, align 8
  %37 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %14, 0
  %38 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %37, ptr addrspace(6) %15, 1
  %39 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %38, i64 %16, 2
  %40 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %39, i64 %17, 3, 0
  %41 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %40, i64 %18, 4, 0
  %42 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %41, ptr %42, align 8
  call void @_mlir_ciface_enablevc_reduce_sum_ar_float(ptr %28, ptr %36, ptr %42, float %19)
  ret void
}

define private void @vsqrt_1d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, ptr addrspace(6) %10, ptr addrspace(6) %11, i64 %12, i64 %13, i64 %14) #0 {
  %16 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %16, ptr addrspace(6) %1, 1
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %17, i64 %2, 2
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, i64 %3, 3, 0
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %4, 4, 0
  %21 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, ptr %21, align 8
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, ptr addrspace(6) %6, 1
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, i64 %7, 2
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %8, 3, 0
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, i64 %9, 4, 0
  %27 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %26, ptr %27, align 8
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %10, 0
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %28, ptr addrspace(6) %11, 1
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, i64 %12, 2
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %13, 3, 0
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, i64 %14, 4, 0
  %33 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %32, ptr %33, align 8
  call void @_mlir_ciface_vsqrt_1d_float(ptr %21, ptr %27, ptr %33)
  ret void
}

define private void @vmaxs_vs_1d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, float %5, ptr addrspace(6) %6, ptr addrspace(6) %7, i64 %8, i64 %9, i64 %10, ptr addrspace(6) %11, ptr addrspace(6) %12, i64 %13, i64 %14, i64 %15) #0 {
  %17 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %18 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %17, ptr addrspace(6) %1, 1
  %19 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %18, i64 %2, 2
  %20 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %19, i64 %3, 3, 0
  %21 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %20, i64 %4, 4, 0
  %22 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %21, ptr %22, align 8
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %6, 0
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, ptr addrspace(6) %7, 1
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %8, 2
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, i64 %9, 3, 0
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %26, i64 %10, 4, 0
  %28 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %27, ptr %28, align 8
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %11, 0
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, ptr addrspace(6) %12, 1
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %13, 2
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, i64 %14, 3, 0
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %32, i64 %15, 4, 0
  %34 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %33, ptr %34, align 8
  call void @_mlir_ciface_vmaxs_vs_1d_float(ptr %22, float %5, ptr %28, ptr %34)
  ret void
}

define private void @vsel_sv_1d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, float %5, ptr addrspace(6) %6, ptr addrspace(6) %7, i64 %8, i64 %9, i64 %10, ptr addrspace(6) %11, ptr addrspace(6) %12, i64 %13, i64 %14, i64 %15, ptr addrspace(6) %16, ptr addrspace(6) %17, i64 %18, i64 %19, i64 %20) #0 {
  %22 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %23 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %22, ptr addrspace(6) %1, 1
  %24 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %23, i64 %2, 2
  %25 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %24, i64 %3, 3, 0
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %25, i64 %4, 4, 0
  %27 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %26, ptr %27, align 8
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %6, 0
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %28, ptr addrspace(6) %7, 1
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, i64 %8, 2
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, i64 %9, 3, 0
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %31, i64 %10, 4, 0
  %33 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %32, ptr %33, align 8
  %34 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %11, 0
  %35 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %34, ptr addrspace(6) %12, 1
  %36 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %35, i64 %13, 2
  %37 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %36, i64 %14, 3, 0
  %38 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %37, i64 %15, 4, 0
  %39 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %38, ptr %39, align 8
  %40 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %16, 0
  %41 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %40, ptr addrspace(6) %17, 1
  %42 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %41, i64 %18, 2
  %43 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %42, i64 %19, 3, 0
  %44 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %43, i64 %20, 4, 0
  %45 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %44, ptr %45, align 8
  call void @_mlir_ciface_vsel_sv_1d_float(ptr %27, float %5, ptr %33, ptr %39, ptr %45)
  ret void
}

define private void @vsel_vv_1d_bool_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(6) %5, ptr addrspace(6) %6, i64 %7, i64 %8, i64 %9, ptr addrspace(6) %10, ptr addrspace(6) %11, i64 %12, i64 %13, i64 %14, ptr addrspace(6) %15, ptr addrspace(6) %16, i64 %17, i64 %18, i64 %19, ptr addrspace(6) %20, ptr addrspace(6) %21, i64 %22, i64 %23, i64 %24) #0 {
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %26, ptr addrspace(6) %1, 1
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %27, i64 %2, 2
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %28, i64 %3, 3, 0
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %29, i64 %4, 4, 0
  %31 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %30, ptr %31, align 8
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %5, 0
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %32, ptr addrspace(6) %6, 1
  %34 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %33, i64 %7, 2
  %35 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %34, i64 %8, 3, 0
  %36 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %35, i64 %9, 4, 0
  %37 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %36, ptr %37, align 8
  %38 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %10, 0
  %39 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %38, ptr addrspace(6) %11, 1
  %40 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %39, i64 %12, 2
  %41 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %40, i64 %13, 3, 0
  %42 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %41, i64 %14, 4, 0
  %43 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %42, ptr %43, align 8
  %44 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %15, 0
  %45 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %44, ptr addrspace(6) %16, 1
  %46 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %45, i64 %17, 2
  %47 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %46, i64 %18, 3, 0
  %48 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %47, i64 %19, 4, 0
  %49 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %48, ptr %49, align 8
  %50 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %20, 0
  %51 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %50, ptr addrspace(6) %21, 1
  %52 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %51, i64 %22, 2
  %53 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %52, i64 %23, 3, 0
  %54 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %53, i64 %24, 4, 0
  %55 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %54, ptr %55, align 8
  call void @_mlir_ciface_vsel_vv_1d_bool_float(ptr %31, ptr %37, ptr %43, ptr %49, ptr %55)
  ret void
}

define private void @vdiv_2d_float(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr addrspace(6) %7, ptr addrspace(6) %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, ptr addrspace(6) %14, ptr addrspace(6) %15, i64 %16, i64 %17, i64 %18, i64 %19, i64 %20, ptr addrspace(6) %21, ptr addrspace(6) %22, i64 %23, i64 %24, i64 %25) #0 {
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %0, 0
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %27, ptr addrspace(6) %1, 1
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %28, i64 %2, 2
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %29, i64 %3, 3, 0
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %30, i64 %5, 4, 0
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %31, i64 %4, 3, 1
  %33 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %32, i64 %6, 4, 1
  %34 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %33, ptr %34, align 8
  %35 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %7, 0
  %36 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %35, ptr addrspace(6) %8, 1
  %37 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %36, i64 %9, 2
  %38 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %37, i64 %10, 3, 0
  %39 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %38, i64 %12, 4, 0
  %40 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %39, i64 %11, 3, 1
  %41 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %40, i64 %13, 4, 1
  %42 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %41, ptr %42, align 8
  %43 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %14, 0
  %44 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %43, ptr addrspace(6) %15, 1
  %45 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %44, i64 %16, 2
  %46 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %45, i64 %17, 3, 0
  %47 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %46, i64 %19, 4, 0
  %48 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %47, i64 %18, 3, 1
  %49 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %48, i64 %20, 4, 1
  %50 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %49, ptr %50, align 8
  %51 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %21, 0
  %52 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %51, ptr addrspace(6) %22, 1
  %53 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %52, i64 %23, 2
  %54 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %53, i64 %24, 3, 0
  %55 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %54, i64 %25, 4, 0
  %56 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %55, ptr %56, align 8
  call void @_mlir_ciface_vdiv_2d_float(ptr %34, ptr %42, ptr %50, ptr %56)
  ret void
}

define private void @store_ubuf_to_gm_1d_bfloat16_t(ptr addrspace(6) %0, ptr addrspace(6) %1, i64 %2, i64 %3, i64 %4, ptr addrspace(1) %5, ptr addrspace(1) %6, i64 %7, i64 %8, i64 %9, i32 %10) #0 {
  %12 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(6) %0, 0
  %13 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %12, ptr addrspace(6) %1, 1
  %14 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %13, i64 %2, 2
  %15 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %14, i64 %3, 3, 0
  %16 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %15, i64 %4, 4, 0
  %17 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [1 x i64], [1 x i64] } %16, ptr %17, align 8
  %18 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] } undef, ptr addrspace(1) %5, 0
  %19 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] } %18, ptr addrspace(1) %6, 1
  %20 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] } %19, i64 %7, 2
  %21 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] } %20, i64 %8, 3, 0
  %22 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] } %21, i64 %9, 4, 0
  %23 = alloca { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] }, i64 1, align 8
  store { ptr addrspace(1), ptr addrspace(1), i64, [1 x i64], [1 x i64] } %22, ptr %23, align 8
  call void @_mlir_ciface_store_ubuf_to_gm_1d_bfloat16_t(ptr %17, ptr %23, i32 %10)
  ret void
}

define private void @load_gm_to_ubuf_2d_bfloat16_t(ptr addrspace(1) %0, ptr addrspace(1) %1, i64 %2, i64 %3, i64 %4, i64 %5, i64 %6, ptr addrspace(6) %7, ptr addrspace(6) %8, i64 %9, i64 %10, i64 %11, i64 %12, i64 %13, i32 %14, bfloat %15, i64 %16) #0 {
  %18 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(1) %0, 0
  %19 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %18, ptr addrspace(1) %1, 1
  %20 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %19, i64 %2, 2
  %21 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %20, i64 %3, 3, 0
  %22 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %21, i64 %5, 4, 0
  %23 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %22, i64 %4, 3, 1
  %24 = insertvalue { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %23, i64 %6, 4, 1
  %25 = alloca { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(1), ptr addrspace(1), i64, [2 x i64], [2 x i64] } %24, ptr %25, align 8
  %26 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } undef, ptr addrspace(6) %7, 0
  %27 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %26, ptr addrspace(6) %8, 1
  %28 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %27, i64 %9, 2
  %29 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %28, i64 %10, 3, 0
  %30 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %29, i64 %12, 4, 0
  %31 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %30, i64 %11, 3, 1
  %32 = insertvalue { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %31, i64 %13, 4, 1
  %33 = alloca { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] }, i64 1, align 8
  store { ptr addrspace(6), ptr addrspace(6), i64, [2 x i64], [2 x i64] } %32, ptr %33, align 8
  call void @_mlir_ciface_load_gm_to_ubuf_2d_bfloat16_t(ptr %25, ptr %33, i32 %14, bfloat %15, i64 %16)
  ret void
}

; Form the Newton system and its initial estimate using runtime scale factors.
define dso_local void @VdnInit.vector(i64 %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, ptr addrspace(1) %5, i32 %6, i32 %7, i32 %8, i32 %9, i64 %virtual_id, float %twiceScale, float %negativeScaleSquared) #1 {
  %11 = alloca i64, i64 1, align 8
  store i64 0, ptr %11, align 4
  %12 = mul i32 %7, %8
  %13 = mul i32 %12, %9
  %14 = add i64 %virtual_id, 0
  %15 = trunc i64 %14 to i32
  call void @arange_1d_int32_t(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 1, i64 0, i64 1)
  %16 = mul i32 %6, 4
  call void @llvm.hivm.BARRIER(i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 4, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 4, i64 1)
  br label %17

17:                                               ; preds = %91, %10
  %18 = phi i32 [ %92, %91 ], [ %15, %10 ]
  %19 = icmp slt i32 %18, %13
  br i1 %19, label %20, label %93

20:                                               ; preds = %17
  %21 = call i64 @llvm.hivm.GET.CTRL()
  %22 = call i64 @llvm.hivm.SBITSET0(i64 %21, i64 56)
  call void @llvm.hivm.SET.CTRL(i64 %22)
  %23 = srem i32 %18, %7
  br label %24

24:                                               ; preds = %27, %20
  %25 = phi i32 [ %90, %27 ], [ %23, %20 ]
  %26 = icmp slt i32 %25, %16
  br i1 %26, label %27, label %91

27:                                               ; preds = %24
  %28 = load i64, ptr %11, align 4
  %29 = urem i64 %28, 2
  %30 = icmp eq i64 %29, 1
  %31 = select i1 %30, ptr addrspace(6) inttoptr (i64 117600 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6))
  %32 = select i1 %30, ptr addrspace(6) inttoptr (i64 117600 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6))
  %33 = urem i64 %28, 2
  %34 = icmp eq i64 %33, 1
  %35 = select i1 %34, ptr addrspace(6) inttoptr (i64 150368 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 68352 to ptr addrspace(6))
  %36 = select i1 %34, ptr addrspace(6) inttoptr (i64 150368 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 68352 to ptr addrspace(6))
  %37 = urem i64 %28, 2
  %38 = icmp eq i64 %37, 1
  %39 = select i1 %38, ptr addrspace(6) inttoptr (i64 133984 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 17152 to ptr addrspace(6))
  %40 = select i1 %38, ptr addrspace(6) inttoptr (i64 133984 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 17152 to ptr addrspace(6))
  %41 = urem i64 %28, 2
  %42 = icmp eq i64 %41, 1
  %43 = select i1 %42, ptr addrspace(6) inttoptr (i64 117600 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6))
  %44 = select i1 %42, ptr addrspace(6) inttoptr (i64 117600 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6))
  %45 = urem i64 %28, 2
  %46 = icmp eq i64 %45, 1
  %47 = select i1 %46, ptr addrspace(6) inttoptr (i64 150368 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 68352 to ptr addrspace(6))
  %48 = select i1 %46, ptr addrspace(6) inttoptr (i64 150368 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 68352 to ptr addrspace(6))
  %49 = urem i64 %28, 2
  %50 = icmp eq i64 %49, 1
  %51 = select i1 %50, ptr addrspace(6) inttoptr (i64 117600 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6))
  %52 = select i1 %50, ptr addrspace(6) inttoptr (i64 117600 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6))
  %53 = urem i64 %28, 2
  %54 = icmp eq i64 %53, 1
  %55 = select i1 %54, ptr addrspace(6) inttoptr (i64 117600 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6))
  %56 = select i1 %54, ptr addrspace(6) inttoptr (i64 117600 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6))
  %57 = urem i64 %28, 2
  %58 = icmp eq i64 %57, 1
  %59 = select i1 %58, ptr addrspace(6) inttoptr (i64 117600 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6))
  %60 = select i1 %58, ptr addrspace(6) inttoptr (i64 117600 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6))
  %61 = urem i64 %28, 2
  %62 = icmp eq i64 %61, 1
  %63 = select i1 %62, ptr addrspace(6) inttoptr (i64 150368 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 68352 to ptr addrspace(6))
  %64 = select i1 %62, ptr addrspace(6) inttoptr (i64 150368 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 68352 to ptr addrspace(6))
  %65 = urem i64 %28, 2
  %66 = icmp eq i64 %65, 1
  %67 = select i1 %66, ptr addrspace(6) inttoptr (i64 117600 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6))
  %68 = select i1 %66, ptr addrspace(6) inttoptr (i64 117600 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6))
  %69 = urem i64 %28, 2
  %70 = trunc i64 %69 to i1
  %71 = xor i1 %70, true
  %72 = zext i1 %71 to i64
  %73 = sdiv i32 %25, 4
  %74 = sext i32 %73 to i64
  %75 = mul i64 %74, 16384
  %76 = sdiv i32 %25, 2
  %77 = srem i32 %76, 2
  %78 = mul i32 %77, 64
  call void @vadds_vs_1d_int32_t(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 1, i32 %78, ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  %79 = srem i32 %25, 2
  %80 = mul i32 %79, 64
  call void @vadds_vs_1d_int32_t(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 1, i32 %80, ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  %81 = sext i32 %78 to i64
  %82 = sext i32 %80 to i64
  %83 = add i64 %82, %75
  %84 = mul i64 %81, 128
  %85 = add i64 %83, %84
  call void @llvm.hivm.WAIT.FLAG.REG(i64 5, i64 4, i64 %72)
  call void @load_gm_to_ubuf_2d_float(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %85, i64 64, i64 64, i64 128, i64 1, ptr addrspace(6) %43, ptr addrspace(6) %44, i64 0, i64 64, i64 64, i64 64, i64 1, i32 0, float 0.000000e+00, i64 0)
  %86 = add i64 %81, %75
  %87 = mul i64 %82, 128
  %88 = add i64 %86, %87
  call void @load_gm_to_ubuf_2d_float(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %88, i64 64, i64 64, i64 128, i64 1, ptr addrspace(6) %39, ptr addrspace(6) %40, i64 0, i64 64, i64 64, i64 64, i64 1, i32 0, float 0.000000e+00, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @broadcast_last_axis_align_2d_int32_t(ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), i64 0, i64 64, i64 1, i64 1, i64 1, ptr addrspace(6) inttoptr (i64 33536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 33536 to ptr addrspace(6)), i64 0, i64 64, i64 64, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 49920 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 49920 to ptr addrspace(6)), i64 0, i64 512, i64 1)
  call void @broadcast_first_axis_align_2d_int32_t(ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)), i64 0, i64 1, i64 64, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 51968 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 51968 to ptr addrspace(6)), i64 0, i64 64, i64 64, i64 64, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcmp_eq_1d_int32_t(ptr addrspace(6) inttoptr (i64 33536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 33536 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 51968 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 51968 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 33536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 33536 to ptr addrspace(6)), i64 0, i64 4096, i64 1)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 5, i64 1, i64 %72)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bool_to_float_1d_with_temp(ptr addrspace(6) inttoptr (i64 33536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 33536 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %47, ptr addrspace(6) %48, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 84736 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84736 to ptr addrspace(6)), i64 0, i64 24, i64 1, i32 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @transpose_2d_with_last_axis_float(ptr addrspace(6) %39, ptr addrspace(6) %40, i64 0, i64 64, i64 64, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 84832 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84832 to ptr addrspace(6)), i64 0, i64 64, i64 64, i64 64, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_float(ptr addrspace(6) %43, ptr addrspace(6) %44, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 84832 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84832 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %51, ptr addrspace(6) %52, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmuls_vs_1d_float(ptr addrspace(6) %51, ptr addrspace(6) %52, i64 0, i64 4096, i64 1, float 5.000000e-01, ptr addrspace(6) %55, ptr addrspace(6) %56, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_float(ptr addrspace(6) %55, ptr addrspace(6) %56, i64 0, i64 4096, i64 1, ptr addrspace(6) %47, ptr addrspace(6) %48, i64 0, i64 4096, i64 1, ptr addrspace(6) %59, ptr addrspace(6) %60, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmuls_vs_1d_float(ptr addrspace(6) %47, ptr addrspace(6) %48, i64 0, i64 4096, i64 1, float %twiceScale, ptr addrspace(6) %63, ptr addrspace(6) %64, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @vmuls_vs_1d_float(ptr addrspace(6) %59, ptr addrspace(6) %60, i64 0, i64 4096, i64 1, float %negativeScaleSquared, ptr addrspace(6) inttoptr (i64 101216 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 101216 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_float(ptr addrspace(6) %63, ptr addrspace(6) %64, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 101216 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 101216 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %35, ptr addrspace(6) %36, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @vmuls_vs_1d_float(ptr addrspace(6) %59, ptr addrspace(6) %60, i64 0, i64 4096, i64 1, float -1.000000e+00, ptr addrspace(6) %67, ptr addrspace(6) %68, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_float(ptr addrspace(6) %67, ptr addrspace(6) %68, i64 0, i64 4096, i64 1, float 0.000000e+00, ptr addrspace(6) %31, ptr addrspace(6) %32, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  ; Complete the Newton system sign change before the tile leaves UB.
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmuls_vs_1d_float(ptr addrspace(6) %31, ptr addrspace(6) %32, i64 0, i64 4096, i64 1, float -1.000000e+00, ptr addrspace(6) %31, ptr addrspace(6) %32, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.BARRIER(i64 5)
  call void @store_ubuf_to_gm_2d_float(ptr addrspace(6) %31, ptr addrspace(6) %32, i64 0, i64 64, i64 64, i64 64, i64 1, ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %85, i64 64, i64 64, i64 128, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 5, i64 4, i64 %72)
  call void @store_ubuf_to_gm_2d_float(ptr addrspace(6) %35, ptr addrspace(6) %36, i64 0, i64 64, i64 64, i64 64, i64 1, ptr addrspace(1) %5, ptr addrspace(1) %5, i64 %85, i64 64, i64 64, i64 128, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 5, i64 1, i64 %72)
  %89 = add i64 %28, 1
  store i64 %89, ptr %11, align 4
  %90 = add nsw i32 %25, %7
  br label %24

91:                                               ; preds = %24
  %92 = add nsw i32 %18, %7
  br label %17

93:                                               ; preds = %17
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 4, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 1)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}

; Apply the five-tap temporal convolution, SiLU and L2 normalization to keys.
define dso_local void @VdnKey.vector(i64 %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, ptr addrspace(1) %5, ptr addrspace(1) %6, i32 %7, i32 %8, i32 %9, i32 %10, i32 %11, i32 %12, i32 %13, i32 %14, i64 %virtual_id) #1 {
  %16 = alloca i64, i64 1, align 8
  store i64 0, ptr %16, align 4
  %17 = mul i32 %12, %13
  %18 = mul i32 %17, %14
  %19 = add i64 %virtual_id, 0
  %20 = trunc i64 %19 to i32
  %21 = add i32 %8, 31
  %22 = sdiv i32 %21, 32
  %23 = mul i32 %11, %7
  %24 = mul i32 %23, %22
  %25 = mul i32 %7, %22
  %26 = mul i32 %7, 128
  %27 = mul i32 %7, 256
  %28 = mul i32 %7, 384
  %29 = mul i32 %7, 512
  call void @broadcast_scalar_float_to_1d(float 0x3EB0C00000000000, ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), i64 0, i64 32, i64 1)
  %30 = sext i32 %8 to i64
  %31 = sext i32 %26 to i64
  %32 = sext i32 %27 to i64
  %33 = sext i32 %28 to i64
  %34 = sext i32 %29 to i64
  call void @broadcast_scalar_int32_t_to_1d(i32 1, ptr addrspace(6) inttoptr (i64 117376 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 117376 to ptr addrspace(6)), i64 0, i64 4096, i64 1)
  call void @broadcast_scalar_int32_t_to_1d(i32 -65536, ptr addrspace(6) inttoptr (i64 133760 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 133760 to ptr addrspace(6)), i64 0, i64 4096, i64 1)
  call void @broadcast_scalar_int32_t_to_1d(i32 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 32, i64 1)
  call void @broadcast_scalar_int32_t_to_1d(i32 -65536, ptr addrspace(6) inttoptr (i64 150272 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150272 to ptr addrspace(6)), i64 0, i64 32, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcmp_eq_1d_float(ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), i64 0, i64 32, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vnot_1d_bool(ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 2)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 3)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 4)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 5)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 6)
  br label %35

35:                                               ; preds = %334, %15
  %36 = phi i32 [ %335, %334 ], [ %20, %15 ]
  %37 = icmp slt i32 %36, %18
  br i1 %37, label %38, label %336

38:                                               ; preds = %35
  %39 = call i64 @llvm.hivm.GET.CTRL()
  %40 = call i64 @llvm.hivm.SBITSET0(i64 %39, i64 56)
  call void @llvm.hivm.SET.CTRL(i64 %40)
  %41 = srem i32 %36, %12
  br label %42

42:                                               ; preds = %319, %38
  %43 = phi i32 [ %333, %319 ], [ %41, %38 ]
  %44 = icmp slt i32 %43, %24
  br i1 %44, label %45, label %334

45:                                               ; preds = %42
  %46 = load i64, ptr %16, align 4
  %47 = urem i64 %46, 2
  %48 = icmp eq i64 %47, 1
  %49 = select i1 %48, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %50 = select i1 %48, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %51 = urem i64 %46, 2
  %52 = icmp eq i64 %51, 1
  %53 = select i1 %52, ptr addrspace(6) inttoptr (i64 84224 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 83968 to ptr addrspace(6))
  %54 = select i1 %52, ptr addrspace(6) inttoptr (i64 84224 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 83968 to ptr addrspace(6))
  %55 = urem i64 %46, 2
  %56 = icmp eq i64 %55, 1
  %57 = select i1 %56, ptr addrspace(6) inttoptr (i64 75776 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 67584 to ptr addrspace(6))
  %58 = select i1 %56, ptr addrspace(6) inttoptr (i64 75776 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 67584 to ptr addrspace(6))
  %59 = urem i64 %46, 2
  %60 = icmp eq i64 %59, 1
  %61 = select i1 %60, ptr addrspace(6) inttoptr (i64 67328 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 67072 to ptr addrspace(6))
  %62 = select i1 %60, ptr addrspace(6) inttoptr (i64 67328 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 67072 to ptr addrspace(6))
  %63 = urem i64 %46, 2
  %64 = icmp eq i64 %63, 1
  %65 = select i1 %64, ptr addrspace(6) inttoptr (i64 58880 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 50688 to ptr addrspace(6))
  %66 = select i1 %64, ptr addrspace(6) inttoptr (i64 58880 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 50688 to ptr addrspace(6))
  %67 = urem i64 %46, 2
  %68 = icmp eq i64 %67, 1
  %69 = select i1 %68, ptr addrspace(6) inttoptr (i64 50432 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 50176 to ptr addrspace(6))
  %70 = select i1 %68, ptr addrspace(6) inttoptr (i64 50432 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 50176 to ptr addrspace(6))
  %71 = urem i64 %46, 2
  %72 = icmp eq i64 %71, 1
  %73 = select i1 %72, ptr addrspace(6) inttoptr (i64 41984 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 33792 to ptr addrspace(6))
  %74 = select i1 %72, ptr addrspace(6) inttoptr (i64 41984 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 33792 to ptr addrspace(6))
  %75 = urem i64 %46, 2
  %76 = icmp eq i64 %75, 1
  %77 = select i1 %76, ptr addrspace(6) inttoptr (i64 33536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 33280 to ptr addrspace(6))
  %78 = select i1 %76, ptr addrspace(6) inttoptr (i64 33536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 33280 to ptr addrspace(6))
  %79 = urem i64 %46, 2
  %80 = icmp eq i64 %79, 1
  %81 = select i1 %80, ptr addrspace(6) inttoptr (i64 25088 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 16896 to ptr addrspace(6))
  %82 = select i1 %80, ptr addrspace(6) inttoptr (i64 25088 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 16896 to ptr addrspace(6))
  %83 = urem i64 %46, 2
  %84 = icmp eq i64 %83, 1
  %85 = select i1 %84, ptr addrspace(6) inttoptr (i64 16640 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 16384 to ptr addrspace(6))
  %86 = select i1 %84, ptr addrspace(6) inttoptr (i64 16640 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 16384 to ptr addrspace(6))
  %87 = urem i64 %46, 2
  %88 = icmp eq i64 %87, 1
  %89 = select i1 %88, ptr addrspace(6) inttoptr (i64 8192 to ptr addrspace(6)), ptr addrspace(6) null
  %90 = select i1 %88, ptr addrspace(6) inttoptr (i64 8192 to ptr addrspace(6)), ptr addrspace(6) null
  %91 = urem i64 %46, 2
  %92 = icmp eq i64 %91, 1
  %93 = select i1 %92, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %94 = select i1 %92, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %95 = urem i64 %46, 2
  %96 = icmp eq i64 %95, 1
  %97 = select i1 %96, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %98 = select i1 %96, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %99 = urem i64 %46, 2
  %100 = icmp eq i64 %99, 1
  %101 = select i1 %100, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %102 = select i1 %100, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %103 = urem i64 %46, 2
  %104 = icmp eq i64 %103, 1
  %105 = select i1 %104, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %106 = select i1 %104, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %107 = urem i64 %46, 2
  %108 = icmp eq i64 %107, 1
  %109 = select i1 %108, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %110 = select i1 %108, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %111 = urem i64 %46, 2
  %112 = icmp eq i64 %111, 1
  %113 = select i1 %112, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %114 = select i1 %112, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %115 = urem i64 %46, 2
  %116 = icmp eq i64 %115, 1
  %117 = select i1 %116, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %118 = select i1 %116, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %119 = urem i64 %46, 2
  %120 = icmp eq i64 %119, 1
  %121 = select i1 %120, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %122 = select i1 %120, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %123 = urem i64 %46, 2
  %124 = icmp eq i64 %123, 1
  %125 = select i1 %124, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %126 = select i1 %124, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %127 = urem i64 %46, 2
  %128 = icmp eq i64 %127, 1
  %129 = select i1 %128, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %130 = select i1 %128, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %131 = urem i64 %46, 2
  %132 = icmp eq i64 %131, 1
  %133 = select i1 %132, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %134 = select i1 %132, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %135 = urem i64 %46, 2
  %136 = icmp eq i64 %135, 1
  %137 = select i1 %136, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %138 = select i1 %136, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %139 = urem i64 %46, 2
  %140 = icmp eq i64 %139, 1
  %141 = select i1 %140, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %142 = select i1 %140, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %143 = urem i64 %46, 2
  %144 = icmp eq i64 %143, 1
  %145 = select i1 %144, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %146 = select i1 %144, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %147 = urem i64 %46, 2
  %148 = icmp eq i64 %147, 1
  %149 = select i1 %148, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %150 = select i1 %148, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %151 = urem i64 %46, 2
  %152 = icmp eq i64 %151, 1
  %153 = select i1 %152, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %154 = select i1 %152, ptr addrspace(6) inttoptr (i64 100864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %155 = urem i64 %46, 2
  %156 = trunc i64 %155 to i1
  %157 = select i1 %156, i64 5, i64 6
  %158 = trunc i64 %155 to i1
  %159 = select i1 %158, i64 3, i64 4
  %160 = trunc i64 %155 to i1
  %161 = select i1 %160, i64 1, i64 2
  %162 = trunc i64 %155 to i1
  %163 = xor i1 %162, true
  %164 = zext i1 %163 to i64
  %165 = sdiv i32 %43, %25
  %166 = sdiv i32 %43, %22
  %167 = srem i32 %166, %7
  %168 = srem i32 %43, %22
  %169 = mul i32 %168, 32
  %170 = mul i32 %167, 128
  %171 = add i32 %165, %9
  %172 = sub i32 %171, 2
  %173 = mul i32 %172, %7
  %174 = add i32 %173, %167
  %175 = mul i32 %174, %8
  %176 = sext i32 %175 to i64
  %177 = sext i32 %169 to i64
  %178 = mul i64 %176, 128
  %179 = mul i64 %177, 128
  %180 = add i64 %178, %179
  %181 = icmp sge i32 %172, 0
  %182 = icmp slt i32 %172, %10
  %183 = icmp sgt i64 %30, %177
  %184 = select i1 %183, i64 %30, i64 %177
  %185 = add i64 %177, 32
  %186 = icmp slt i64 %185, %184
  %187 = select i1 %186, i64 %185, i64 %184
  %188 = mul i64 %177, -1
  %189 = add i64 %187, %188
  %190 = zext i1 %181 to i64
  %191 = zext i1 %182 to i64
  %192 = mul i64 %191, 32
  %193 = icmp sgt i64 %192, 0
  %194 = select i1 %193, i64 %192, i64 0
  %195 = mul i64 %190, 32
  %196 = icmp sgt i64 %195, 0
  %197 = select i1 %196, i64 %195, i64 0
  %198 = mul i64 %177, -1
  %199 = add i64 %187, %198
  %200 = icmp sgt i64 %199, 0
  %201 = select i1 %200, i64 %199, i64 0
  %202 = icmp slt i64 %201, %197
  %203 = select i1 %202, i64 %201, i64 %197
  %204 = icmp slt i64 %203, %194
  %205 = select i1 %204, i64 %203, i64 %194
  %206 = icmp slt i64 %205, 32
  br i1 %206, label %207, label %208

207:                                              ; preds = %45
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %89, ptr addrspace(6) %90, i64 0, i64 4096, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %208

208:                                              ; preds = %207, %45
  %209 = mul i64 %205, 128
  %210 = mul i64 %205, 128
  call void @llvm.hivm.WAIT.FLAG.REG(i64 1, i64 4, i64 %161)
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %180, i64 %209, i64 1, ptr addrspace(6) %89, ptr addrspace(6) %90, i64 0, i64 %210, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %89, ptr addrspace(6) %90, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %211 = sext i32 %170 to i64
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %211, i64 128, i64 1, ptr addrspace(6) %85, ptr addrspace(6) %86, i64 0, i64 128, i64 1, i32 0, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %85, ptr addrspace(6) %86, i64 0, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 128, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_2d_float(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 1, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %212 = add i32 %171, -1
  %213 = mul i32 %212, %7
  %214 = add i32 %213, %167
  %215 = mul i32 %214, %8
  %216 = sext i32 %215 to i64
  %217 = mul i64 %216, 128
  %218 = mul i64 %177, 128
  %219 = add i64 %217, %218
  %220 = icmp sge i32 %212, 0
  %221 = icmp slt i32 %212, %10
  %222 = zext i1 %220 to i64
  %223 = zext i1 %221 to i64
  %224 = mul i64 %223, 32
  %225 = icmp sgt i64 %224, 0
  %226 = select i1 %225, i64 %224, i64 0
  %227 = mul i64 %222, 32
  %228 = icmp sgt i64 %227, 0
  %229 = select i1 %228, i64 %227, i64 0
  %230 = icmp slt i64 %201, %229
  %231 = select i1 %230, i64 %201, i64 %229
  %232 = icmp slt i64 %231, %226
  %233 = select i1 %232, i64 %231, i64 %226
  %234 = icmp slt i64 %233, 32
  br i1 %234, label %235, label %236

235:                                              ; preds = %208
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %81, ptr addrspace(6) %82, i64 0, i64 4096, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %236

236:                                              ; preds = %235, %208
  %237 = mul i64 %233, 128
  %238 = mul i64 %233, 128
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %219, i64 %237, i64 1, ptr addrspace(6) %81, ptr addrspace(6) %82, i64 0, i64 %238, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %81, ptr addrspace(6) %82, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %239 = add i64 %31, %211
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %239, i64 128, i64 1, ptr addrspace(6) %77, ptr addrspace(6) %78, i64 0, i64 128, i64 1, i32 0, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %77, ptr addrspace(6) %78, i64 0, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), i64 0, i64 128, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_2d_float(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), i64 0, i64 1, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 5, i64 1, i64 %164)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %93, ptr addrspace(6) %94, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_float(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %93, ptr addrspace(6) %94, i64 0, i64 4096, i64 1, ptr addrspace(6) %97, ptr addrspace(6) %98, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %97, ptr addrspace(6) %98, i64 0, i64 4096, i64 1, ptr addrspace(6) %101, ptr addrspace(6) %102, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %101, ptr addrspace(6) %102, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %240 = mul i32 %171, %7
  %241 = add i32 %240, %167
  %242 = mul i32 %241, %8
  %243 = sext i32 %242 to i64
  %244 = mul i64 %243, 128
  %245 = mul i64 %177, 128
  %246 = add i64 %244, %245
  %247 = icmp sge i32 %171, 0
  %248 = icmp slt i32 %171, %10
  %249 = zext i1 %247 to i64
  %250 = zext i1 %248 to i64
  %251 = mul i64 %250, 32
  %252 = icmp sgt i64 %251, 0
  %253 = select i1 %252, i64 %251, i64 0
  %254 = mul i64 %249, 32
  %255 = icmp sgt i64 %254, 0
  %256 = select i1 %255, i64 %254, i64 0
  %257 = icmp slt i64 %201, %256
  %258 = select i1 %257, i64 %201, i64 %256
  %259 = icmp slt i64 %258, %253
  %260 = select i1 %259, i64 %258, i64 %253
  %261 = icmp slt i64 %260, 32
  br i1 %261, label %262, label %263

262:                                              ; preds = %236
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %73, ptr addrspace(6) %74, i64 0, i64 4096, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %263

263:                                              ; preds = %262, %236
  %264 = mul i64 %260, 128
  %265 = mul i64 %260, 128
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %246, i64 %264, i64 1, ptr addrspace(6) %73, ptr addrspace(6) %74, i64 0, i64 %265, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %73, ptr addrspace(6) %74, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %266 = add i64 %32, %211
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %266, i64 128, i64 1, ptr addrspace(6) %69, ptr addrspace(6) %70, i64 0, i64 128, i64 1, i32 0, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %69, ptr addrspace(6) %70, i64 0, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), i64 0, i64 128, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_2d_float(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), i64 0, i64 1, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %105, ptr addrspace(6) %106, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_float(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %105, ptr addrspace(6) %106, i64 0, i64 4096, i64 1, ptr addrspace(6) %109, ptr addrspace(6) %110, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %109, ptr addrspace(6) %110, i64 0, i64 4096, i64 1, ptr addrspace(6) %113, ptr addrspace(6) %114, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %113, ptr addrspace(6) %114, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %267 = add i32 %171, 1
  %268 = mul i32 %267, %7
  %269 = add i32 %268, %167
  %270 = mul i32 %269, %8
  %271 = sext i32 %270 to i64
  %272 = mul i64 %271, 128
  %273 = mul i64 %177, 128
  %274 = add i64 %272, %273
  %275 = icmp sge i32 %267, 0
  %276 = icmp slt i32 %267, %10
  %277 = zext i1 %275 to i64
  %278 = zext i1 %276 to i64
  %279 = mul i64 %278, 32
  %280 = icmp sgt i64 %279, 0
  %281 = select i1 %280, i64 %279, i64 0
  %282 = mul i64 %277, 32
  %283 = icmp sgt i64 %282, 0
  %284 = select i1 %283, i64 %282, i64 0
  %285 = icmp slt i64 %201, %284
  %286 = select i1 %285, i64 %201, i64 %284
  %287 = icmp slt i64 %286, %281
  %288 = select i1 %287, i64 %286, i64 %281
  %289 = icmp slt i64 %288, 32
  br i1 %289, label %290, label %291

290:                                              ; preds = %263
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %65, ptr addrspace(6) %66, i64 0, i64 4096, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %291

291:                                              ; preds = %290, %263
  %292 = mul i64 %288, 128
  %293 = mul i64 %288, 128
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %274, i64 %292, i64 1, ptr addrspace(6) %65, ptr addrspace(6) %66, i64 0, i64 %293, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %65, ptr addrspace(6) %66, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %294 = add i64 %33, %211
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %294, i64 128, i64 1, ptr addrspace(6) %61, ptr addrspace(6) %62, i64 0, i64 128, i64 1, i32 0, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %61, ptr addrspace(6) %62, i64 0, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), i64 0, i64 128, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 1, i64 4, i64 %161)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_2d_float(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), i64 0, i64 1, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %117, ptr addrspace(6) %118, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_float(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %117, ptr addrspace(6) %118, i64 0, i64 4096, i64 1, ptr addrspace(6) %121, ptr addrspace(6) %122, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %121, ptr addrspace(6) %122, i64 0, i64 4096, i64 1, ptr addrspace(6) %125, ptr addrspace(6) %126, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %125, ptr addrspace(6) %126, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %295 = add i32 %171, 2
  %296 = mul i32 %295, %7
  %297 = add i32 %296, %167
  %298 = mul i32 %297, %8
  %299 = sext i32 %298 to i64
  %300 = mul i64 %299, 128
  %301 = mul i64 %177, 128
  %302 = add i64 %300, %301
  %303 = icmp sge i32 %295, 0
  %304 = icmp slt i32 %295, %10
  %305 = zext i1 %303 to i64
  %306 = zext i1 %304 to i64
  %307 = mul i64 %306, 32
  %308 = icmp sgt i64 %307, 0
  %309 = select i1 %308, i64 %307, i64 0
  %310 = mul i64 %305, 32
  %311 = icmp sgt i64 %310, 0
  %312 = select i1 %311, i64 %310, i64 0
  %313 = icmp slt i64 %201, %312
  %314 = select i1 %313, i64 %201, i64 %312
  %315 = icmp slt i64 %314, %309
  %316 = select i1 %315, i64 %314, i64 %309
  %317 = icmp slt i64 %316, 32
  br i1 %317, label %318, label %319

318:                                              ; preds = %291
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %57, ptr addrspace(6) %58, i64 0, i64 4096, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %319

319:                                              ; preds = %318, %291
  %320 = mul i64 %316, 128
  %321 = mul i64 %316, 128
  call void @llvm.hivm.WAIT.FLAG.REG(i64 1, i64 4, i64 %159)
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %302, i64 %320, i64 1, ptr addrspace(6) %57, ptr addrspace(6) %58, i64 0, i64 %321, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %57, ptr addrspace(6) %58, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 1, i64 4, i64 %159)
  %322 = add i64 %34, %211
  call void @llvm.hivm.WAIT.FLAG.REG(i64 1, i64 4, i64 %157)
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %322, i64 128, i64 1, ptr addrspace(6) %53, ptr addrspace(6) %54, i64 0, i64 128, i64 1, i32 0, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %53, ptr addrspace(6) %54, i64 0, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), i64 0, i64 128, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 1, i64 4, i64 %157)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_2d_float(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 183168 to ptr addrspace(6)), i64 0, i64 1, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %129, ptr addrspace(6) %130, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_float(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %129, ptr addrspace(6) %130, i64 0, i64 4096, i64 1, ptr addrspace(6) %133, ptr addrspace(6) %134, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %133, ptr addrspace(6) %134, i64 0, i64 4096, i64 1, ptr addrspace(6) %137, ptr addrspace(6) %138, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %137, ptr addrspace(6) %138, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmuls_vs_1d_float(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, float -1.000000e+00, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_float(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, float 0.000000e+00, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vexp_1d_float(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_float(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, float 1.000000e+00, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vdiv_1d_float(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 32767, ptr addrspace(6) %141, ptr addrspace(6) %142, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vshrs_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 16, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 117376 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 117376 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_int32_t(ptr addrspace(6) %141, ptr addrspace(6) %142, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %145, ptr addrspace(6) %146, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) %145, ptr addrspace(6) %146, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 133760 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 133760 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %149, ptr addrspace(6) %150, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_1d_float(ptr addrspace(6) %149, ptr addrspace(6) %150, i64 0, i64 4096, i64 1, ptr addrspace(6) %149, ptr addrspace(6) %150, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @enablevc_reduce_sum_ar_float(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 1, i64 1, i64 1, ptr addrspace(6) inttoptr (i64 166912 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166912 to ptr addrspace(6)), i64 0, i64 2048, i64 1, float 0.000000e+00)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vsqrt_1d_float(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 1, i32 32767, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vshrs_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 1, i32 16, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_int32_t(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166784 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150272 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150272 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcmp_eq_1d_float(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150528 to ptr addrspace(6)), i64 0, i64 32, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vnot_1d_bool(ptr addrspace(6) inttoptr (i64 150528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150528 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150528 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @vmaxs_vs_1d_float(ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 1, float 0x3EB0C00000000000, ptr addrspace(6) inttoptr (i64 150560 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150560 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vsel_sv_1d_float(ptr addrspace(6) inttoptr (i64 150528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150528 to ptr addrspace(6)), i64 0, i64 32, i64 1, float 0x3EB0C00000000000, ptr addrspace(6) inttoptr (i64 150560 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150560 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150688 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150688 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150816 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150816 to ptr addrspace(6)), i64 0, i64 16, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vsel_vv_1d_bool_float(ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 117248 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150400 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150688 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150688 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150528 to ptr addrspace(6)), i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150656 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150656 to ptr addrspace(6)), i64 0, i64 8, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vdiv_2d_float(ptr addrspace(6) %149, ptr addrspace(6) %150, i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 150528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150528 to ptr addrspace(6)), i64 0, i64 32, i64 1, i64 1, i64 1, ptr addrspace(6) %153, ptr addrspace(6) %154, i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 150656 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150656 to ptr addrspace(6)), i64 0, i64 256, i64 1)
  %323 = mul i32 %165, %7
  %324 = add i32 %323, %167
  %325 = mul i32 %324, %8
  %326 = sext i32 %325 to i64
  %327 = mul i64 %326, 128
  %328 = mul i64 %177, 128
  %329 = add i64 %327, %328
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %153, ptr addrspace(6) %154, i64 0, i64 4096, i64 1, ptr addrspace(6) %49, ptr addrspace(6) %50, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  %330 = mul i64 %189, 128
  %331 = mul i64 %189, 128
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.BARRIER(i64 5)
  call void @store_ubuf_to_gm_1d_bfloat16_t(ptr addrspace(6) %49, ptr addrspace(6) %50, i64 0, i64 %330, i64 1, ptr addrspace(1) %5, ptr addrspace(1) %5, i64 %329, i64 %331, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 5, i64 1, i64 %164)
  %332 = add i64 %46, 1
  store i64 %332, ptr %16, align 4
  %333 = add nsw i32 %43, %12
  br label %42

334:                                              ; preds = %42
  %335 = add nsw i32 %36, %12
  br label %35

336:                                              ; preds = %35
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 2)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 3)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 4)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 5)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 6)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 1)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}

; Prepare keys and gated values for text or video without convolution.
define dso_local void @VdnKV.vector(i64 %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, ptr addrspace(1) %5, ptr addrspace(1) %6, ptr addrspace(1) %7, i32 %8, i32 %9, i32 %10, i32 %11, i32 %12, i32 %13, i64 %virtual_id) #1 {
  %15 = alloca i64, i64 1, align 8
  store i64 0, ptr %15, align 4
  %16 = mul i32 %11, %12
  %17 = mul i32 %16, %13
  %18 = add i64 %virtual_id, 0
  %19 = trunc i64 %18 to i32
  %20 = mul i32 %8, %9
  %21 = add i32 %10, 63
  %22 = sdiv i32 %21, 64
  %23 = mul i32 %20, %22
  %24 = mul i32 %9, %22
  call void @broadcast_scalar_float_to_1d(float 0x3EB0C00000000000, ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  %25 = sext i32 %9 to i64
  %26 = mul i64 %25, 128
  %27 = sext i32 %10 to i64
  call void @broadcast_scalar_int32_t_to_1d(i32 1, ptr addrspace(6) inttoptr (i64 98560 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 98560 to ptr addrspace(6)), i64 0, i64 8192, i64 1)
  call void @broadcast_scalar_int32_t_to_1d(i32 -65536, ptr addrspace(6) inttoptr (i64 131328 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131328 to ptr addrspace(6)), i64 0, i64 8192, i64 1)
  call void @broadcast_scalar_int32_t_to_1d(i32 1, ptr addrspace(6) inttoptr (i64 164096 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164096 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  call void @broadcast_scalar_int32_t_to_1d(i32 -65536, ptr addrspace(6) inttoptr (i64 164352 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164352 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcmp_eq_1d_float(ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vnot_1d_bool(ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 2)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 4, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 4, i64 1)
  br label %28

28:                                               ; preds = %155, %14
  %29 = phi i32 [ %156, %155 ], [ %19, %14 ]
  %30 = icmp slt i32 %29, %17
  br i1 %30, label %31, label %157

31:                                               ; preds = %28
  %32 = call i64 @llvm.hivm.GET.CTRL()
  %33 = call i64 @llvm.hivm.SBITSET0(i64 %32, i64 56)
  call void @llvm.hivm.SET.CTRL(i64 %33)
  %34 = srem i32 %29, %11
  br label %35

35:                                               ; preds = %150, %31
  %36 = phi i32 [ %154, %150 ], [ %34, %31 ]
  %37 = icmp slt i32 %36, %23
  br i1 %37, label %38, label %155

38:                                               ; preds = %35
  %39 = load i64, ptr %15, align 4
  %40 = urem i64 %39, 2
  %41 = icmp eq i64 %40, 1
  %42 = select i1 %41, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %43 = select i1 %41, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %44 = urem i64 %39, 2
  %45 = icmp eq i64 %44, 1
  %46 = select i1 %45, ptr addrspace(6) inttoptr (i64 65664 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6))
  %47 = select i1 %45, ptr addrspace(6) inttoptr (i64 65664 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6))
  %48 = urem i64 %39, 2
  %49 = icmp eq i64 %48, 1
  %50 = select i1 %49, ptr addrspace(6) inttoptr (i64 16384 to ptr addrspace(6)), ptr addrspace(6) null
  %51 = select i1 %49, ptr addrspace(6) inttoptr (i64 16384 to ptr addrspace(6)), ptr addrspace(6) null
  %52 = urem i64 %39, 2
  %53 = icmp eq i64 %52, 1
  %54 = select i1 %53, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %55 = select i1 %53, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %56 = urem i64 %39, 2
  %57 = icmp eq i64 %56, 1
  %58 = select i1 %57, ptr addrspace(6) inttoptr (i64 16384 to ptr addrspace(6)), ptr addrspace(6) null
  %59 = select i1 %57, ptr addrspace(6) inttoptr (i64 16384 to ptr addrspace(6)), ptr addrspace(6) null
  %60 = urem i64 %39, 2
  %61 = icmp eq i64 %60, 1
  %62 = select i1 %61, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %63 = select i1 %61, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %64 = urem i64 %39, 2
  %65 = icmp eq i64 %64, 1
  %66 = select i1 %65, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %67 = select i1 %65, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %68 = urem i64 %39, 2
  %69 = icmp eq i64 %68, 1
  %70 = select i1 %69, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %71 = select i1 %69, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %72 = urem i64 %39, 2
  %73 = icmp eq i64 %72, 1
  %74 = select i1 %73, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %75 = select i1 %73, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %76 = urem i64 %39, 2
  %77 = icmp eq i64 %76, 1
  %78 = select i1 %77, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %79 = select i1 %77, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %80 = urem i64 %39, 2
  %81 = icmp eq i64 %80, 1
  %82 = select i1 %81, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %83 = select i1 %81, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %84 = urem i64 %39, 2
  %85 = icmp eq i64 %84, 1
  %86 = select i1 %85, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %87 = select i1 %85, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6))
  %88 = urem i64 %39, 2
  %89 = icmp eq i64 %88, 1
  %90 = select i1 %89, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %91 = select i1 %89, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %92 = urem i64 %39, 2
  %93 = icmp eq i64 %92, 1
  %94 = select i1 %93, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %95 = select i1 %93, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %96 = urem i64 %39, 2
  %97 = icmp eq i64 %96, 1
  %98 = select i1 %97, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %99 = select i1 %97, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %100 = urem i64 %39, 2
  %101 = icmp eq i64 %100, 1
  %102 = select i1 %101, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %103 = select i1 %101, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %104 = urem i64 %39, 2
  %105 = trunc i64 %104 to i1
  %106 = xor i1 %105, true
  %107 = zext i1 %106 to i64
  %108 = sdiv i32 %36, %24
  %109 = sdiv i32 %36, %22
  %110 = srem i32 %109, %9
  %111 = srem i32 %36, %22
  %112 = mul i32 %111, 64
  %113 = mul i32 %108, %10
  %114 = mul i32 %108, %9
  %115 = add i32 %114, %110
  %116 = mul i32 %115, %10
  %117 = sext i32 %113 to i64
  %118 = sext i32 %112 to i64
  %119 = sext i32 %110 to i64
  %120 = mul i64 %119, 128
  %121 = add i64 %117, %118
  %122 = mul i64 %121, %25
  %123 = mul i64 %122, 128
  %124 = add i64 %120, %123
  %125 = icmp sgt i64 %27, %118
  %126 = select i1 %125, i64 %27, i64 %118
  %127 = add i64 %118, 64
  %128 = icmp slt i64 %127, %126
  %129 = select i1 %128, i64 %127, i64 %126
  %130 = mul i64 %118, -1
  %131 = add i64 %129, %130
  %132 = icmp slt i64 %131, 64
  br i1 %132, label %133, label %134

133:                                              ; preds = %38
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 0)
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %58, ptr addrspace(6) %59, i64 0, i64 8192, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %134

134:                                              ; preds = %133, %38
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 2)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 5, i64 4, i64 %107)
  call void @load_gm_to_ubuf_2d_bfloat16_t(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %124, i64 %131, i64 128, i64 %26, i64 1, ptr addrspace(6) %58, ptr addrspace(6) %59, i64 0, i64 %131, i64 128, i64 128, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %58, ptr addrspace(6) %59, i64 0, i64 8192, i64 1, ptr addrspace(6) %62, ptr addrspace(6) %63, i64 0, i64 8192, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmuls_vs_1d_float(ptr addrspace(6) %62, ptr addrspace(6) %63, i64 0, i64 8192, i64 1, float -1.000000e+00, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_float(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, float 0.000000e+00, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vexp_1d_float(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_float(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, float 1.000000e+00, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vdiv_1d_float(ptr addrspace(6) %62, ptr addrspace(6) %63, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) %66, ptr addrspace(6) %67, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_int32_t(ptr addrspace(6) %66, ptr addrspace(6) %67, i64 0, i64 8192, i64 1, i32 32767, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vshrs_vs_1d_int32_t(ptr addrspace(6) %66, ptr addrspace(6) %67, i64 0, i64 8192, i64 1, i32 16, ptr addrspace(6) %70, ptr addrspace(6) %71, i64 0, i64 8192, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) %70, ptr addrspace(6) %71, i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 98560 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 98560 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) %74, ptr addrspace(6) %75, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_int32_t(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) %74, ptr addrspace(6) %75, i64 0, i64 8192, i64 1, ptr addrspace(6) %78, ptr addrspace(6) %79, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) %78, ptr addrspace(6) %79, i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 131328 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131328 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) %82, ptr addrspace(6) %83, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_1d_float(ptr addrspace(6) %82, ptr addrspace(6) %83, i64 0, i64 8192, i64 1, ptr addrspace(6) %82, ptr addrspace(6) %83, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @enablevc_reduce_sum_ar_float(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, i64 1, i64 1, ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), i64 0, i64 4096, i64 1, float 0.000000e+00)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vsqrt_1d_float(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, i32 32767, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vshrs_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, i32 16, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164096 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164096 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_int32_t(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164352 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164352 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcmp_eq_1d_float(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vnot_1d_bool(ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @vmaxs_vs_1d_float(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 1, float 0x3EB0C00000000000, ptr addrspace(6) inttoptr (i64 288 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 288 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vsel_sv_1d_float(ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), i64 0, i64 64, i64 1, float 0x3EB0C00000000000, ptr addrspace(6) inttoptr (i64 288 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 288 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 544 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 544 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 800 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 800 to ptr addrspace(6)), i64 0, i64 16, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vsel_vv_1d_bool_float(ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 98304 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 544 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 544 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)), i64 0, i64 8, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vdiv_2d_float(ptr addrspace(6) %82, ptr addrspace(6) %83, i64 0, i64 64, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), i64 0, i64 64, i64 1, i64 1, i64 1, ptr addrspace(6) %86, ptr addrspace(6) %87, i64 0, i64 64, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)), i64 0, i64 512, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  %135 = sext i32 %116 to i64
  %136 = mul i64 %135, 128
  %137 = mul i64 %118, 128
  %138 = add i64 %136, %137
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %86, ptr addrspace(6) %87, i64 0, i64 8192, i64 1, ptr addrspace(6) %54, ptr addrspace(6) %55, i64 0, i64 8192, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  %139 = mul i64 %131, 128
  %140 = mul i64 %131, 128
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @store_ubuf_to_gm_1d_bfloat16_t(ptr addrspace(6) %54, ptr addrspace(6) %55, i64 0, i64 %139, i64 1, ptr addrspace(1) %6, ptr addrspace(1) %6, i64 %138, i64 %140, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 0)
  br i1 %132, label %141, label %142

141:                                              ; preds = %134
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %50, ptr addrspace(6) %51, i64 0, i64 8192, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 1)
  br label %142

142:                                              ; preds = %141, %134
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @load_gm_to_ubuf_2d_bfloat16_t(ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %124, i64 %131, i64 128, i64 %26, i64 1, ptr addrspace(6) %50, ptr addrspace(6) %51, i64 0, i64 %131, i64 128, i64 128, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %50, ptr addrspace(6) %51, i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 8192, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmuls_vs_1d_float(ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 8192, i64 1, float -1.000000e+00, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_float(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, float 0.000000e+00, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vexp_1d_float(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_float(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, float 1.000000e+00, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vdiv_1d_float(ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 8192, i64 1, i32 32767, ptr addrspace(6) %90, ptr addrspace(6) %91, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vshrs_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 8192, i64 1, i32 16, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 8192, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 98560 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 98560 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_int32_t(ptr addrspace(6) %90, ptr addrspace(6) %91, i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) %94, ptr addrspace(6) %95, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) %94, ptr addrspace(6) %95, i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 131328 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131328 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) %98, ptr addrspace(6) %99, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  %frame_rows = mul i32 %9, %10
  %143 = mul i32 %108, %frame_rows
  %144 = mul i32 %110, %10
  %145 = sext i32 %143 to i64
  %146 = sext i32 %144 to i64
  %147 = add i64 %118, %145
  %148 = add i64 %147, %146
  br i1 %132, label %149, label %150

149:                                              ; preds = %142
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %46, ptr addrspace(6) %47, i64 0, i64 64, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 1)
  br label %150

150:                                              ; preds = %149, %142
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %5, ptr addrspace(1) %5, i64 %148, i64 %131, i64 1, ptr addrspace(6) %46, ptr addrspace(6) %47, i64 0, i64 %131, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %46, ptr addrspace(6) %47, i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, i32 32767, ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vshrs_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, i32 16, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164096 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164096 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_int32_t(ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164352 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164352 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_2d_float(ptr addrspace(6) %98, ptr addrspace(6) %99, i64 0, i64 64, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), i64 0, i64 64, i64 1, i64 1, i64 1, ptr addrspace(6) %102, ptr addrspace(6) %103, i64 0, i64 64, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 165120 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 165120 to ptr addrspace(6)), i64 0, i64 512, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %102, ptr addrspace(6) %103, i64 0, i64 8192, i64 1, ptr addrspace(6) %42, ptr addrspace(6) %43, i64 0, i64 8192, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 2)
  %151 = mul i64 %131, 128
  %152 = mul i64 %131, 128
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @store_ubuf_to_gm_1d_bfloat16_t(ptr addrspace(6) %42, ptr addrspace(6) %43, i64 0, i64 %151, i64 1, ptr addrspace(1) %7, ptr addrspace(1) %7, i64 %138, i64 %152, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 5, i64 4, i64 %107)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 1)
  %153 = add i64 %39, 1
  store i64 %153, ptr %15, align 4
  %154 = add nsw i32 %36, %11
  br label %35

155:                                              ; preds = %35
  %156 = add nsw i32 %29, %11
  br label %28

157:                                              ; preds = %28
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 4, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 2)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 1)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}

; Apply SiLU and L2 normalization to queries and pack them for readout.
define dso_local void @VdnQuery.vector(i64 %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, i32 %5, i32 %6, i32 %7, i32 %8, i32 %9, i32 %10, i64 %virtual_id) #1 {
  %12 = alloca i64, i64 1, align 8
  store i64 0, ptr %12, align 4
  %13 = mul i32 %8, %9
  %14 = mul i32 %13, %10
  %15 = add i64 %virtual_id, 0
  %16 = trunc i64 %15 to i32
  %17 = mul i32 %5, %6
  %18 = add i32 %7, 63
  %19 = sdiv i32 %18, 64
  %20 = mul i32 %17, %19
  %21 = mul i32 %6, %19
  call void @broadcast_scalar_float_to_1d(float 0x3EB0C00000000000, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  %22 = sext i32 %6 to i64
  %23 = mul i64 %22, 128
  %24 = sext i32 %7 to i64
  call void @broadcast_scalar_int32_t_to_1d(i32 1, ptr addrspace(6) inttoptr (i64 65792 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65792 to ptr addrspace(6)), i64 0, i64 8192, i64 1)
  call void @broadcast_scalar_int32_t_to_1d(i32 -65536, ptr addrspace(6) inttoptr (i64 98560 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 98560 to ptr addrspace(6)), i64 0, i64 8192, i64 1)
  call void @broadcast_scalar_int32_t_to_1d(i32 1, ptr addrspace(6) inttoptr (i64 131328 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131328 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  call void @broadcast_scalar_int32_t_to_1d(i32 -65536, ptr addrspace(6) inttoptr (i64 131584 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131584 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcmp_eq_1d_float(ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vnot_1d_bool(ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 4, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 4, i64 1)
  br label %25

25:                                               ; preds = %100, %11
  %26 = phi i32 [ %101, %100 ], [ %16, %11 ]
  %27 = icmp slt i32 %26, %14
  br i1 %27, label %28, label %102

28:                                               ; preds = %25
  %29 = call i64 @llvm.hivm.GET.CTRL()
  %30 = call i64 @llvm.hivm.SBITSET0(i64 %29, i64 56)
  call void @llvm.hivm.SET.CTRL(i64 %30)
  %31 = srem i32 %26, %8
  br label %32

32:                                               ; preds = %91, %28
  %33 = phi i32 [ %99, %91 ], [ %31, %28 ]
  %34 = icmp slt i32 %33, %20
  br i1 %34, label %35, label %100

35:                                               ; preds = %32
  %36 = load i64, ptr %12, align 4
  %37 = urem i64 %36, 2
  %38 = icmp eq i64 %37, 1
  %39 = select i1 %38, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %40 = select i1 %38, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %41 = urem i64 %36, 2
  %42 = icmp eq i64 %41, 1
  %43 = select i1 %42, ptr addrspace(6) inttoptr (i64 16384 to ptr addrspace(6)), ptr addrspace(6) null
  %44 = select i1 %42, ptr addrspace(6) inttoptr (i64 16384 to ptr addrspace(6)), ptr addrspace(6) null
  %45 = urem i64 %36, 2
  %46 = icmp eq i64 %45, 1
  %47 = select i1 %46, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %48 = select i1 %46, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %49 = urem i64 %36, 2
  %50 = icmp eq i64 %49, 1
  %51 = select i1 %50, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %52 = select i1 %50, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %53 = urem i64 %36, 2
  %54 = icmp eq i64 %53, 1
  %55 = select i1 %54, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %56 = select i1 %54, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %57 = urem i64 %36, 2
  %58 = icmp eq i64 %57, 1
  %59 = select i1 %58, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %60 = select i1 %58, ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), ptr addrspace(6) null
  %61 = urem i64 %36, 2
  %62 = trunc i64 %61 to i1
  %63 = xor i1 %62, true
  %64 = zext i1 %63 to i64
  %65 = sdiv i32 %33, %21
  %66 = sdiv i32 %33, %19
  %67 = srem i32 %66, %6
  %68 = srem i32 %33, %19
  %69 = mul i32 %68, 64
  %70 = mul i32 %65, %7
  %71 = mul i32 %65, %6
  %72 = add i32 %71, %67
  %73 = mul i32 %72, %7
  %74 = sext i32 %70 to i64
  %75 = sext i32 %69 to i64
  %76 = sext i32 %67 to i64
  %77 = mul i64 %76, 128
  %78 = add i64 %74, %75
  %79 = mul i64 %78, %22
  %80 = mul i64 %79, 128
  %81 = add i64 %77, %80
  %82 = icmp sgt i64 %24, %75
  %83 = select i1 %82, i64 %24, i64 %75
  %84 = add i64 %75, 64
  %85 = icmp slt i64 %84, %83
  %86 = select i1 %85, i64 %84, i64 %83
  %87 = mul i64 %75, -1
  %88 = add i64 %86, %87
  %89 = icmp slt i64 %88, 64
  br i1 %89, label %90, label %91

90:                                               ; preds = %35
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 0)
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %43, ptr addrspace(6) %44, i64 0, i64 8192, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %91

91:                                               ; preds = %90, %35
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 1)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 5, i64 4, i64 %64)
  call void @load_gm_to_ubuf_2d_bfloat16_t(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %81, i64 %88, i64 128, i64 %23, i64 1, ptr addrspace(6) %43, ptr addrspace(6) %44, i64 0, i64 %88, i64 128, i64 128, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %43, ptr addrspace(6) %44, i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 8192, i64 1, i32 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmuls_vs_1d_float(ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 8192, i64 1, float -1.000000e+00, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_float(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, float 0.000000e+00, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vexp_1d_float(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_float(ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, float 1.000000e+00, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vdiv_1d_float(ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 8192, i64 1, i32 32767, ptr addrspace(6) %47, ptr addrspace(6) %48, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vshrs_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 8192, i64 1, i32 16, ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 8192, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 65792 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65792 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_int32_t(ptr addrspace(6) %47, ptr addrspace(6) %48, i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) %51, ptr addrspace(6) %52, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) %51, ptr addrspace(6) %52, i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 98560 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 98560 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) %55, ptr addrspace(6) %56, i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_1d_float(ptr addrspace(6) %55, ptr addrspace(6) %56, i64 0, i64 8192, i64 1, ptr addrspace(6) %55, ptr addrspace(6) %56, i64 0, i64 8192, i64 1, ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 8192, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @enablevc_reduce_sum_ar_float(ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 64, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, i64 1, i64 1, ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164864 to ptr addrspace(6)), i64 0, i64 4096, i64 1, float 0.000000e+00)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vsqrt_1d_float(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, i32 32767, ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vshrs_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, i32 16, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 131328 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131328 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_int32_t(ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 131584 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131584 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcmp_eq_1d_float(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 64, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vnot_1d_bool(ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @vmaxs_vs_1d_float(ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, float 0x3EB0C00000000000, ptr addrspace(6) inttoptr (i64 131872 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131872 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vsel_sv_1d_float(ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 64, i64 1, float 0x3EB0C00000000000, ptr addrspace(6) inttoptr (i64 131872 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131872 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 132128 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 132128 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 132384 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 132384 to ptr addrspace(6)), i64 0, i64 16, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vsel_vv_1d_bool_float(ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 164608 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 132128 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 132128 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 64, i64 1, ptr addrspace(6) inttoptr (i64 132096 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 132096 to ptr addrspace(6)), i64 0, i64 8, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vdiv_2d_float(ptr addrspace(6) %55, ptr addrspace(6) %56, i64 0, i64 64, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 131840 to ptr addrspace(6)), i64 0, i64 64, i64 1, i64 1, i64 1, ptr addrspace(6) %59, ptr addrspace(6) %60, i64 0, i64 64, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 132096 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 132096 to ptr addrspace(6)), i64 0, i64 512, i64 1)
  %92 = sext i32 %73 to i64
  %93 = mul i64 %92, 128
  %94 = mul i64 %75, 128
  %95 = add i64 %93, %94
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %59, ptr addrspace(6) %60, i64 0, i64 8192, i64 1, ptr addrspace(6) %39, ptr addrspace(6) %40, i64 0, i64 8192, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 1)
  %96 = mul i64 %88, 128
  %97 = mul i64 %88, 128
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @store_ubuf_to_gm_1d_bfloat16_t(ptr addrspace(6) %39, ptr addrspace(6) %40, i64 0, i64 %96, i64 1, ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %95, i64 %97, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 5, i64 4, i64 %64)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 1)
  %98 = add i64 %36, 1
  store i64 %98, ptr %12, align 4
  %99 = add nsw i32 %33, %8
  br label %32

100:                                              ; preds = %32
  %101 = add nsw i32 %26, %8
  br label %25

102:                                              ; preds = %25
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 4, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 1)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}

; Apply the five-tap temporal convolution, SiLU and beta gate to values.
define dso_local void @VdnValue.vector(i64 %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, ptr addrspace(1) %5, ptr addrspace(1) %6, i32 %7, i32 %8, i32 %9, i32 %10, i32 %11, i32 %12, i32 %13, i32 %14, i64 %virtual_id) #1 {
  %16 = alloca i64, i64 1, align 8
  store i64 0, ptr %16, align 4
  %17 = mul i32 %12, %13
  %18 = mul i32 %17, %14
  %19 = add i64 %virtual_id, 0
  %20 = trunc i64 %19 to i32
  %21 = add i32 %8, 31
  %22 = sdiv i32 %21, 32
  %23 = mul i32 %11, %7
  %24 = mul i32 %23, %22
  %25 = mul i32 %7, %22
  %26 = mul i32 %7, 128
  %27 = mul i32 %7, 256
  %28 = mul i32 %7, 384
  %29 = mul i32 %7, 512
  %30 = sext i32 %8 to i64
  %31 = sext i32 %26 to i64
  %32 = sext i32 %27 to i64
  %33 = sext i32 %28 to i64
  %34 = sext i32 %29 to i64
  call void @broadcast_scalar_int32_t_to_1d(i32 1, ptr addrspace(6) inttoptr (i64 117376 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 117376 to ptr addrspace(6)), i64 0, i64 4096, i64 1)
  call void @broadcast_scalar_int32_t_to_1d(i32 -65536, ptr addrspace(6) inttoptr (i64 133760 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 133760 to ptr addrspace(6)), i64 0, i64 4096, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 5, i64 1, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 2)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 3)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 4)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 5)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 6)
  br label %35

35:                                               ; preds = %334, %15
  %36 = phi i32 [ %335, %334 ], [ %20, %15 ]
  %37 = icmp slt i32 %36, %18
  br i1 %37, label %38, label %336

38:                                               ; preds = %35
  %39 = call i64 @llvm.hivm.GET.CTRL()
  %40 = call i64 @llvm.hivm.SBITSET0(i64 %39, i64 56)
  call void @llvm.hivm.SET.CTRL(i64 %40)
  %41 = srem i32 %36, %12
  br label %42

42:                                               ; preds = %326, %38
  %43 = phi i32 [ %333, %326 ], [ %41, %38 ]
  %44 = icmp slt i32 %43, %24
  br i1 %44, label %45, label %334

45:                                               ; preds = %42
  %46 = load i64, ptr %16, align 4
  %47 = urem i64 %46, 2
  %48 = icmp eq i64 %47, 1
  %49 = select i1 %48, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %50 = select i1 %48, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %51 = urem i64 %46, 2
  %52 = icmp eq i64 %51, 1
  %53 = select i1 %52, ptr addrspace(6) inttoptr (i64 84544 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %54 = select i1 %52, ptr addrspace(6) inttoptr (i64 84544 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84480 to ptr addrspace(6))
  %55 = urem i64 %46, 2
  %56 = icmp eq i64 %55, 1
  %57 = select i1 %56, ptr addrspace(6) inttoptr (i64 84224 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 83968 to ptr addrspace(6))
  %58 = select i1 %56, ptr addrspace(6) inttoptr (i64 84224 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 83968 to ptr addrspace(6))
  %59 = urem i64 %46, 2
  %60 = icmp eq i64 %59, 1
  %61 = select i1 %60, ptr addrspace(6) inttoptr (i64 75776 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 67584 to ptr addrspace(6))
  %62 = select i1 %60, ptr addrspace(6) inttoptr (i64 75776 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 67584 to ptr addrspace(6))
  %63 = urem i64 %46, 2
  %64 = icmp eq i64 %63, 1
  %65 = select i1 %64, ptr addrspace(6) inttoptr (i64 67328 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 67072 to ptr addrspace(6))
  %66 = select i1 %64, ptr addrspace(6) inttoptr (i64 67328 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 67072 to ptr addrspace(6))
  %67 = urem i64 %46, 2
  %68 = icmp eq i64 %67, 1
  %69 = select i1 %68, ptr addrspace(6) inttoptr (i64 58880 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 50688 to ptr addrspace(6))
  %70 = select i1 %68, ptr addrspace(6) inttoptr (i64 58880 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 50688 to ptr addrspace(6))
  %71 = urem i64 %46, 2
  %72 = icmp eq i64 %71, 1
  %73 = select i1 %72, ptr addrspace(6) inttoptr (i64 50432 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 50176 to ptr addrspace(6))
  %74 = select i1 %72, ptr addrspace(6) inttoptr (i64 50432 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 50176 to ptr addrspace(6))
  %75 = urem i64 %46, 2
  %76 = icmp eq i64 %75, 1
  %77 = select i1 %76, ptr addrspace(6) inttoptr (i64 41984 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 33792 to ptr addrspace(6))
  %78 = select i1 %76, ptr addrspace(6) inttoptr (i64 41984 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 33792 to ptr addrspace(6))
  %79 = urem i64 %46, 2
  %80 = icmp eq i64 %79, 1
  %81 = select i1 %80, ptr addrspace(6) inttoptr (i64 33536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 33280 to ptr addrspace(6))
  %82 = select i1 %80, ptr addrspace(6) inttoptr (i64 33536 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 33280 to ptr addrspace(6))
  %83 = urem i64 %46, 2
  %84 = icmp eq i64 %83, 1
  %85 = select i1 %84, ptr addrspace(6) inttoptr (i64 25088 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 16896 to ptr addrspace(6))
  %86 = select i1 %84, ptr addrspace(6) inttoptr (i64 25088 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 16896 to ptr addrspace(6))
  %87 = urem i64 %46, 2
  %88 = icmp eq i64 %87, 1
  %89 = select i1 %88, ptr addrspace(6) inttoptr (i64 16640 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 16384 to ptr addrspace(6))
  %90 = select i1 %88, ptr addrspace(6) inttoptr (i64 16640 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 16384 to ptr addrspace(6))
  %91 = urem i64 %46, 2
  %92 = icmp eq i64 %91, 1
  %93 = select i1 %92, ptr addrspace(6) inttoptr (i64 8192 to ptr addrspace(6)), ptr addrspace(6) null
  %94 = select i1 %92, ptr addrspace(6) inttoptr (i64 8192 to ptr addrspace(6)), ptr addrspace(6) null
  %95 = urem i64 %46, 2
  %96 = icmp eq i64 %95, 1
  %97 = select i1 %96, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %98 = select i1 %96, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %99 = urem i64 %46, 2
  %100 = icmp eq i64 %99, 1
  %101 = select i1 %100, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %102 = select i1 %100, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %103 = urem i64 %46, 2
  %104 = icmp eq i64 %103, 1
  %105 = select i1 %104, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %106 = select i1 %104, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %107 = urem i64 %46, 2
  %108 = icmp eq i64 %107, 1
  %109 = select i1 %108, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %110 = select i1 %108, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %111 = urem i64 %46, 2
  %112 = icmp eq i64 %111, 1
  %113 = select i1 %112, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %114 = select i1 %112, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %115 = urem i64 %46, 2
  %116 = icmp eq i64 %115, 1
  %117 = select i1 %116, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %118 = select i1 %116, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %119 = urem i64 %46, 2
  %120 = icmp eq i64 %119, 1
  %121 = select i1 %120, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %122 = select i1 %120, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %123 = urem i64 %46, 2
  %124 = icmp eq i64 %123, 1
  %125 = select i1 %124, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %126 = select i1 %124, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %127 = urem i64 %46, 2
  %128 = icmp eq i64 %127, 1
  %129 = select i1 %128, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %130 = select i1 %128, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %131 = urem i64 %46, 2
  %132 = icmp eq i64 %131, 1
  %133 = select i1 %132, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %134 = select i1 %132, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %135 = urem i64 %46, 2
  %136 = icmp eq i64 %135, 1
  %137 = select i1 %136, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %138 = select i1 %136, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %139 = urem i64 %46, 2
  %140 = icmp eq i64 %139, 1
  %141 = select i1 %140, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %142 = select i1 %140, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %143 = urem i64 %46, 2
  %144 = icmp eq i64 %143, 1
  %145 = select i1 %144, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %146 = select i1 %144, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %147 = urem i64 %46, 2
  %148 = icmp eq i64 %147, 1
  %149 = select i1 %148, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %150 = select i1 %148, ptr addrspace(6) inttoptr (i64 100992 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 84608 to ptr addrspace(6))
  %151 = urem i64 %46, 2
  %152 = trunc i64 %151 to i1
  %153 = select i1 %152, i64 5, i64 6
  %154 = trunc i64 %151 to i1
  %155 = select i1 %154, i64 3, i64 4
  %156 = trunc i64 %151 to i1
  %157 = select i1 %156, i64 1, i64 2
  %158 = trunc i64 %151 to i1
  %159 = xor i1 %158, true
  %160 = zext i1 %159 to i64
  %161 = sdiv i32 %43, %25
  %162 = sdiv i32 %43, %22
  %163 = srem i32 %162, %7
  %164 = srem i32 %43, %22
  %165 = mul i32 %164, 32
  %166 = mul i32 %163, 128
  %167 = add i32 %161, %9
  %168 = sub i32 %167, 2
  %169 = mul i32 %168, %7
  %170 = add i32 %169, %163
  %171 = mul i32 %170, %8
  %172 = sext i32 %171 to i64
  %173 = sext i32 %165 to i64
  %174 = mul i64 %172, 128
  %175 = mul i64 %173, 128
  %176 = add i64 %174, %175
  %177 = icmp sge i32 %168, 0
  %178 = icmp slt i32 %168, %10
  %179 = icmp sgt i64 %30, %173
  %180 = select i1 %179, i64 %30, i64 %173
  %181 = add i64 %173, 32
  %182 = icmp slt i64 %181, %180
  %183 = select i1 %182, i64 %181, i64 %180
  %184 = mul i64 %173, -1
  %185 = add i64 %183, %184
  %186 = zext i1 %177 to i64
  %187 = zext i1 %178 to i64
  %188 = mul i64 %187, 32
  %189 = icmp sgt i64 %188, 0
  %190 = select i1 %189, i64 %188, i64 0
  %191 = mul i64 %186, 32
  %192 = icmp sgt i64 %191, 0
  %193 = select i1 %192, i64 %191, i64 0
  %194 = mul i64 %173, -1
  %195 = add i64 %183, %194
  %196 = icmp sgt i64 %195, 0
  %197 = select i1 %196, i64 %195, i64 0
  %198 = icmp slt i64 %197, %193
  %199 = select i1 %198, i64 %197, i64 %193
  %200 = icmp slt i64 %199, %190
  %201 = select i1 %200, i64 %199, i64 %190
  %202 = icmp slt i64 %201, 32
  br i1 %202, label %203, label %204

203:                                              ; preds = %45
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %93, ptr addrspace(6) %94, i64 0, i64 4096, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %204

204:                                              ; preds = %203, %45
  %205 = mul i64 %201, 128
  %206 = mul i64 %201, 128
  call void @llvm.hivm.WAIT.FLAG.REG(i64 1, i64 4, i64 %157)
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %176, i64 %205, i64 1, ptr addrspace(6) %93, ptr addrspace(6) %94, i64 0, i64 %206, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %93, ptr addrspace(6) %94, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %207 = sext i32 %166 to i64
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %207, i64 128, i64 1, ptr addrspace(6) %89, ptr addrspace(6) %90, i64 0, i64 128, i64 1, i32 0, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %89, ptr addrspace(6) %90, i64 0, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 128, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_2d_float(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 1, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %208 = add i32 %167, -1
  %209 = mul i32 %208, %7
  %210 = add i32 %209, %163
  %211 = mul i32 %210, %8
  %212 = sext i32 %211 to i64
  %213 = mul i64 %212, 128
  %214 = mul i64 %173, 128
  %215 = add i64 %213, %214
  %216 = icmp sge i32 %208, 0
  %217 = icmp slt i32 %208, %10
  %218 = zext i1 %216 to i64
  %219 = zext i1 %217 to i64
  %220 = mul i64 %219, 32
  %221 = icmp sgt i64 %220, 0
  %222 = select i1 %221, i64 %220, i64 0
  %223 = mul i64 %218, 32
  %224 = icmp sgt i64 %223, 0
  %225 = select i1 %224, i64 %223, i64 0
  %226 = icmp slt i64 %197, %225
  %227 = select i1 %226, i64 %197, i64 %225
  %228 = icmp slt i64 %227, %222
  %229 = select i1 %228, i64 %227, i64 %222
  %230 = icmp slt i64 %229, 32
  br i1 %230, label %231, label %232

231:                                              ; preds = %204
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %85, ptr addrspace(6) %86, i64 0, i64 4096, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %232

232:                                              ; preds = %231, %204
  %233 = mul i64 %229, 128
  %234 = mul i64 %229, 128
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %215, i64 %233, i64 1, ptr addrspace(6) %85, ptr addrspace(6) %86, i64 0, i64 %234, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %85, ptr addrspace(6) %86, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %235 = add i64 %31, %207
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %235, i64 128, i64 1, ptr addrspace(6) %81, ptr addrspace(6) %82, i64 0, i64 128, i64 1, i32 0, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %81, ptr addrspace(6) %82, i64 0, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), i64 0, i64 128, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_2d_float(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), i64 0, i64 1, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 5, i64 1, i64 %160)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %97, ptr addrspace(6) %98, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_float(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %97, ptr addrspace(6) %98, i64 0, i64 4096, i64 1, ptr addrspace(6) %101, ptr addrspace(6) %102, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %101, ptr addrspace(6) %102, i64 0, i64 4096, i64 1, ptr addrspace(6) %105, ptr addrspace(6) %106, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %105, ptr addrspace(6) %106, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %236 = mul i32 %167, %7
  %237 = add i32 %236, %163
  %238 = mul i32 %237, %8
  %239 = sext i32 %238 to i64
  %240 = mul i64 %239, 128
  %241 = mul i64 %173, 128
  %242 = add i64 %240, %241
  %243 = icmp sge i32 %167, 0
  %244 = icmp slt i32 %167, %10
  %245 = zext i1 %243 to i64
  %246 = zext i1 %244 to i64
  %247 = mul i64 %246, 32
  %248 = icmp sgt i64 %247, 0
  %249 = select i1 %248, i64 %247, i64 0
  %250 = mul i64 %245, 32
  %251 = icmp sgt i64 %250, 0
  %252 = select i1 %251, i64 %250, i64 0
  %253 = icmp slt i64 %197, %252
  %254 = select i1 %253, i64 %197, i64 %252
  %255 = icmp slt i64 %254, %249
  %256 = select i1 %255, i64 %254, i64 %249
  %257 = icmp slt i64 %256, 32
  br i1 %257, label %258, label %259

258:                                              ; preds = %232
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %77, ptr addrspace(6) %78, i64 0, i64 4096, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %259

259:                                              ; preds = %258, %232
  %260 = mul i64 %256, 128
  %261 = mul i64 %256, 128
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %242, i64 %260, i64 1, ptr addrspace(6) %77, ptr addrspace(6) %78, i64 0, i64 %261, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %77, ptr addrspace(6) %78, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %262 = add i64 %32, %207
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %262, i64 128, i64 1, ptr addrspace(6) %73, ptr addrspace(6) %74, i64 0, i64 128, i64 1, i32 0, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %73, ptr addrspace(6) %74, i64 0, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), i64 0, i64 128, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_2d_float(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), i64 0, i64 1, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %109, ptr addrspace(6) %110, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_float(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %109, ptr addrspace(6) %110, i64 0, i64 4096, i64 1, ptr addrspace(6) %113, ptr addrspace(6) %114, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %113, ptr addrspace(6) %114, i64 0, i64 4096, i64 1, ptr addrspace(6) %117, ptr addrspace(6) %118, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %117, ptr addrspace(6) %118, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %263 = add i32 %167, 1
  %264 = mul i32 %263, %7
  %265 = add i32 %264, %163
  %266 = mul i32 %265, %8
  %267 = sext i32 %266 to i64
  %268 = mul i64 %267, 128
  %269 = mul i64 %173, 128
  %270 = add i64 %268, %269
  %271 = icmp sge i32 %263, 0
  %272 = icmp slt i32 %263, %10
  %273 = zext i1 %271 to i64
  %274 = zext i1 %272 to i64
  %275 = mul i64 %274, 32
  %276 = icmp sgt i64 %275, 0
  %277 = select i1 %276, i64 %275, i64 0
  %278 = mul i64 %273, 32
  %279 = icmp sgt i64 %278, 0
  %280 = select i1 %279, i64 %278, i64 0
  %281 = icmp slt i64 %197, %280
  %282 = select i1 %281, i64 %197, i64 %280
  %283 = icmp slt i64 %282, %277
  %284 = select i1 %283, i64 %282, i64 %277
  %285 = icmp slt i64 %284, 32
  br i1 %285, label %286, label %287

286:                                              ; preds = %259
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %69, ptr addrspace(6) %70, i64 0, i64 4096, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %287

287:                                              ; preds = %286, %259
  %288 = mul i64 %284, 128
  %289 = mul i64 %284, 128
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %270, i64 %288, i64 1, ptr addrspace(6) %69, ptr addrspace(6) %70, i64 0, i64 %289, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %69, ptr addrspace(6) %70, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %290 = add i64 %33, %207
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %290, i64 128, i64 1, ptr addrspace(6) %65, ptr addrspace(6) %66, i64 0, i64 128, i64 1, i32 0, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %65, ptr addrspace(6) %66, i64 0, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), i64 0, i64 128, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_2d_float(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), i64 0, i64 1, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %121, ptr addrspace(6) %122, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_float(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %121, ptr addrspace(6) %122, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  %291 = add i32 %167, 2
  %292 = mul i32 %291, %7
  %293 = add i32 %292, %163
  %294 = mul i32 %293, %8
  %295 = sext i32 %294 to i64
  %296 = mul i64 %295, 128
  %297 = mul i64 %173, 128
  %298 = add i64 %296, %297
  %299 = icmp sge i32 %291, 0
  %300 = icmp slt i32 %291, %10
  %301 = zext i1 %299 to i64
  %302 = zext i1 %300 to i64
  %303 = mul i64 %302, 32
  %304 = icmp sgt i64 %303, 0
  %305 = select i1 %304, i64 %303, i64 0
  %306 = mul i64 %301, 32
  %307 = icmp sgt i64 %306, 0
  %308 = select i1 %307, i64 %306, i64 0
  %309 = icmp slt i64 %197, %308
  %310 = select i1 %309, i64 %197, i64 %308
  %311 = icmp slt i64 %310, %305
  %312 = select i1 %311, i64 %310, i64 %305
  %313 = icmp slt i64 %312, 32
  br i1 %313, label %314, label %315

314:                                              ; preds = %287
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %61, ptr addrspace(6) %62, i64 0, i64 4096, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %315

315:                                              ; preds = %314, %287
  %316 = mul i64 %312, 128
  %317 = mul i64 %312, 128
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %3, ptr addrspace(1) %3, i64 %298, i64 %316, i64 1, ptr addrspace(6) %61, ptr addrspace(6) %62, i64 0, i64 %317, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %61, ptr addrspace(6) %62, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 1, i64 4, i64 %157)
  %318 = add i64 %34, %207
  call void @llvm.hivm.WAIT.FLAG.REG(i64 1, i64 4, i64 %155)
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %4, ptr addrspace(1) %4, i64 %318, i64 128, i64 1, ptr addrspace(6) %57, ptr addrspace(6) %58, i64 0, i64 128, i64 1, i32 0, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %57, ptr addrspace(6) %58, i64 0, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), i64 0, i64 128, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 1, i64 4, i64 %155)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_2d_float(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 182912 to ptr addrspace(6)), i64 0, i64 1, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %125, ptr addrspace(6) %126, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_float(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %125, ptr addrspace(6) %126, i64 0, i64 4096, i64 1, ptr addrspace(6) %129, ptr addrspace(6) %130, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %129, ptr addrspace(6) %130, i64 0, i64 4096, i64 1, ptr addrspace(6) %133, ptr addrspace(6) %134, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %133, ptr addrspace(6) %134, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmuls_vs_1d_float(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, float -1.000000e+00, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_float(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, float 0.000000e+00, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vexp_1d_float(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_float(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, float 1.000000e+00, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vdiv_1d_float(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 32767, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vshrs_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 16, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 117376 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 117376 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_int32_t(ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 133760 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 133760 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  %319 = mul i32 %161, %7
  %320 = add i32 %319, %163
  %321 = mul i32 %320, %8
  %322 = sext i32 %321 to i64
  %323 = add i64 %322, %173
  %324 = icmp slt i64 %185, 32
  br i1 %324, label %325, label %326

325:                                              ; preds = %315
  call void @broadcast_scalar_bfloat16_t_to_1d(bfloat 0xR0000, ptr addrspace(6) %53, ptr addrspace(6) %54, i64 0, i64 32, i64 1)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 4, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 0)
  br label %326

326:                                              ; preds = %325, %315
  call void @llvm.hivm.WAIT.FLAG.REG(i64 1, i64 4, i64 %153)
  call void @load_gm_to_ubuf_1d_bfloat16_t(ptr addrspace(1) %6, ptr addrspace(1) %6, i64 %323, i64 %185, i64 1, ptr addrspace(6) %53, ptr addrspace(6) %54, i64 0, i64 %185, i64 1, i32 2, bfloat 0xR0000, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @vcast_bfloat16_t_to_float_1d_with_mode(ptr addrspace(6) %53, ptr addrspace(6) %54, i64 0, i64 32, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 32, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 1, i64 4, i64 %153)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadds_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 32767, ptr addrspace(6) %137, ptr addrspace(6) %138, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vshrs_vs_1d_int32_t(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, i32 16, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 117376 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 117376 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vadd_1d_int32_t(ptr addrspace(6) %137, ptr addrspace(6) %138, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 166528 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %141, ptr addrspace(6) %142, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vand_1d_int32_t(ptr addrspace(6) %141, ptr addrspace(6) %142, i64 0, i64 4096, i64 1, ptr addrspace(6) inttoptr (i64 133760 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 133760 to ptr addrspace(6)), i64 0, i64 4096, i64 1, ptr addrspace(6) %145, ptr addrspace(6) %146, i64 0, i64 4096, i64 1, ptr addrspace(6) null, ptr addrspace(6) null, i64 0, i64 0, i64 1)
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vmul_2d_float(ptr addrspace(6) %145, ptr addrspace(6) %146, i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150144 to ptr addrspace(6)), i64 0, i64 32, i64 1, i64 1, i64 1, ptr addrspace(6) %149, ptr addrspace(6) %150, i64 0, i64 32, i64 128, i64 128, i64 1, ptr addrspace(6) inttoptr (i64 150272 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 150272 to ptr addrspace(6)), i64 0, i64 256, i64 1)
  %327 = mul i64 %322, 128
  %328 = mul i64 %173, 128
  %329 = add i64 %327, %328
  call void @llvm.hivm.BARRIER(i64 1)
  call void @vcast_float_to_bfloat16_t_1d_with_mode(ptr addrspace(6) %149, ptr addrspace(6) %150, i64 0, i64 4096, i64 1, ptr addrspace(6) %49, ptr addrspace(6) %50, i64 0, i64 4096, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  %330 = mul i64 %185, 128
  %331 = mul i64 %185, 128
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.BARRIER(i64 5)
  call void @store_ubuf_to_gm_1d_bfloat16_t(ptr addrspace(6) %49, ptr addrspace(6) %50, i64 0, i64 %330, i64 1, ptr addrspace(1) %5, ptr addrspace(1) %5, i64 %329, i64 %331, i64 1, i32 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 5, i64 1, i64 %160)
  %332 = add i64 %46, 1
  store i64 %332, ptr %16, align 4
  %333 = add nsw i32 %43, %12
  br label %42

334:                                              ; preds = %42
  %335 = add nsw i32 %36, %12
  br label %35

336:                                              ; preds = %35
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 1)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 2)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 3)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 4)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 5)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 4, i64 6)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5, i64 1, i64 1)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}

attributes #0 = { alwaysinline }
attributes #1 = { alwaysinline }
attributes #2 = { nounwind readnone  }
attributes #3 = { nounwind  inaccessiblememonly }
attributes #4 = { nounwind }

; CANN 8.5 references the unsuffixed names from Ascend C.
@VdnInit = dso_local alias void (i64, ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), i32, i32, i32, i32, i64, float, float), ptr @VdnInit.vector
@VdnKey = dso_local alias void (i64, ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), i32, i32, i32, i32, i32, i32, i32, i32, i64), ptr @VdnKey.vector
@VdnKV = dso_local alias void (i64, ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), i32, i32, i32, i32, i32, i32, i64), ptr @VdnKV.vector
@VdnQuery = dso_local alias void (i64, ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), i32, i32, i32, i32, i32, i32, i64), ptr @VdnQuery.vector
@VdnValue = dso_local alias void (i64, ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), ptr addrspace(1), i32, i32, i32, i32, i32, i32, i32, i32, i64), ptr @VdnValue.vector
