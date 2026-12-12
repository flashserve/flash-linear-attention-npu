# 反向推导与易错点

采用逐步状态定义，所有量是单 head；列向量 k、b 属于 DK，v、wg 属于 DV，S 是 DK×DV：

```text
Stilde_t = exp(g_t)[:,None] * S_(t-1)
r_t      = wg_t*v_t - (b_t*k_t)^T Stilde_t
S_t      = Stilde_t + k_t[:,None]*r_t[None,:]
o_t      = scale*q_t^T S_t
```

这条 recurrence 是独立 autograd 证明路径，不含三角求逆及 chunk 公式。chunk 路径取有效长 c：

```text
G=cumsum(g), gamma=exp(G), rho_ij=exp(G_i-G_j) only when i>=j
E=gamma*b*K; Z=wg*V
T_ij=sum_d b_id*K_id*K_jd*rho_ijd       (i>j)
A=(I+T)^(-1); Y=A E; U=A Z; R=U-Y S
Qg=scale*gamma*Q; Kt=exp(G_last-G)*K
Aqk_ij=scale*sum_d Q_id*K_jd*rho_ijd   (i>=j)
O=Qg S+Aqk R
Snext=gamma_last[:,None]*S+Kt.T R
```

由 R=AZ−AE S 得到 dY=−dR S.T、dZ=A.T dR、E0=A.T dY，以及完整 dA=dR Z.T+dY E.T。利用 `dA=-A dT A`，矩阵内积展开得到 `dT=-A.T dA A.T`；T 严格下三角，所以 `J=dA A.T; D=-tril(A.T J,-1)`。不能丢掉 dAerase，不能把 b 从 E 外提，不能交换左右两次 A 转置。

```text
X=tril(dO R.T)
Q0=dO S.T
dR=Aqk.T dO+Kt dSnext
dSprev=Qg.T dO+gamma_last[:,None]*dSnext-Y.T dR
F=R dSnext.T
Lq_i=sum_(j<=i) X_ij*K_j*rho_ij
Lb_i=sum_(j<i)  D_ij*K_j*rho_ij
Rk_j=sum_(i>=j) scale*X_ij*Q_i*rho_ij
     +sum_(i>j) D_ij*b_i*K_i*rho_ij
dq=scale*gamma*Q0+scale*Lq
dk=gamma*b*E0+delta*F+b*Lb+Rk
db=gamma*K*E0+K*Lb
dv=dZ*wg; dwg=dZ*V
dG=scale*Q*gamma*Q0+b*K*gamma*E0-K*delta*F
   +scale*Q*Lq+b*K*Lb-K*Rk
tail=gamma_last*sum_DV(dSnext*S)+sum_rows(K*delta*F)
dG[c-1]+=tail
dg=reverse_cumsum(dG)  # only within this chunk
```

归约对左右位置的贡献符号相反：同一 rho 对 Gi 是正、Gj 是负；由 delta=exp(Glast−G) 产生的 Glast 导数必须另外累加。dSnext 是本 chunk 入口反向 carry，必须保留到 F 和 tail 完成，不能提前被 dSprev 覆盖。b=0 时 db 仍可非零，故 `dE*E/b` 不合法。

验证覆盖长度 0/1/63/64/65/129、多个 head、空 varlen、norm、strong decay、b=wg=0、RAW 两模式、PREFIX 缓存、guard STE、实际 DK=DV=128，以及 scalar beta 同时绑定 b/wg 时的梯度求和。详细结果见 evidence/reference-verification.json。这里没有 NPU 性能或精度达标的推断。
