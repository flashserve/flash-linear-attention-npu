// S21/S22. Included in namespace Gdn2 after Kernel's declaration.
template<uint32_t D> CATLASS_DEVICE void Kernel<D>::Local(Work w,uint64_t bank) {
 auto xv=resource.ubBuf.GetBufferByByte<float>(64*1024);
 auto dv=resource.ubBuf.GetBufferByByte<float>(80*1024);
#if CATLASS_ARCH == 2201
 const bool tiled = Tiled();
 if (tiled) {
  bool resident = false;
  if (HasBands()) resident = Bands(w, bank);
  else PairRows(w, bank);
  if (TileGradients())
   return LocalRows(w, bank, resident);
 }
 else
#endif
 {
 LoadWs(xv,X(w,bank),4096);LoadWs(dv,bank+Tile::DMAT,4096);
 }
 LoadWs(T(27),bank+Tile::GPREFIX+(w.rows-1)*D);Exp(T(28),T(27),D);VB();Zero(T(26));
 for(uint32_t i=sub*32;i<(sub+1)*32&&i<w.rows;++i){
  In(T(0),Q,w,i);In(T(1),K,w,i);In(T(2),B,w,i);
  LoadWs(T(3),bank+Tile::GPREFIX+i*D);Exp(T(4),T(3),D);VB();
  Sub(T(5),T(27),T(3),D);VB();Exp(T(5),T(5),D);VB();
#if CATLASS_ARCH == 2201
  if (tiled) {
   LoadWs(T(6),bank+Tile::QG+i*D);
   LoadWs(T(7),bank+Tile::KT+i*D);
   LoadWs(T(8),bank+Tile::DO32+i*D);
  } else
#endif
  {
  Zero(T(6));Zero(T(7));Zero(T(8));
  for(uint32_t j=0;j<=i;++j){
   In(T(9),K,w,j);LoadWs(T(12),bank+Tile::GPREFIX+j*D);
   Sub(T(13),T(3),T(12),D);VB();Exp(T(13),T(13),D);VB();
   Mul(T(14),T(9),T(13),D);VB();Muls(T(15),T(14),xv.GetValue(i*64+j),D);VB();Add(T(6),T(6),T(15),D);VB();
   if(j<i){Muls(T(15),T(14),-dv.GetValue(i*64+j),D);VB();Add(T(7),T(7),T(15),D);VB();}
  }
  for(uint32_t j=i;j<w.rows;++j){
   In(T(10),Q,w,j);LoadWs(T(12),bank+Tile::GPREFIX+j*D);
   Sub(T(13),T(12),T(3),D);VB();Exp(T(13),T(13),D);VB();
   Muls(T(14),T(10),p.scale*xv.GetValue(j*64+i),D);VB();
   if(j>i){In(T(9),K,w,j);In(T(11),B,w,j);Mul(T(15),T(9),T(11),D);VB();Muls(T(15),T(15),-dv.GetValue(j*64+i),D);VB();Add(T(14),T(14),T(15),D);VB();}
   Mul(T(14),T(14),T(13),D);VB();Add(T(8),T(8),T(14),D);VB();
  }
  }
  LoadWs(T(16),Q0(w,bank)+i*D);LoadWs(T(17),bank+Tile::E0+i*D);
  LoadWs(T(18),bank+Tile::F+i*D);LoadWs(T(19),bank+Tile::DZ+i*D);
  // dq = scale*(gamma*Q0 + Lq)
  Mul(T(22),T(4),T(16),D);VB();Add(T(22),T(22),T(6),D);VB();Muls(T(22),T(22),p.scale,D);VB();
  // db = K*(gamma*Tile::E0 + Lb); dk = b*(gamma*Tile::E0+Lb)+delta*Tile::F+Rk
  Mul(T(24),T(4),T(17),D);VB();Add(T(24),T(24),T(7),D);VB();
  Mul(T(23),T(24),T(2),D);VB();Mul(T(24),T(24),T(1),D);VB();
  Mul(T(14),T(5),T(18),D);VB();Add(T(23),T(23),T(14),D);VB();Add(T(23),T(23),T(8),D);VB();
  // dG = Q*dq + b*db - K*(delta*Tile::F + Rk), before normalization VJP.
  Mul(T(25),T(0),T(22),D);VB();Mul(T(15),T(2),T(24),D);VB();Add(T(25),T(25),T(15),D);VB();
  Mul(T(15),T(1),T(14),D);VB();Add(T(26),T(26),T(15),D);VB();Sub(T(25),T(25),T(15),D);VB();
  Mul(T(15),T(1),T(8),D);VB();Sub(T(25),T(25),T(15),D);VB();StoreWs(bank+Tile::DGLOCAL+i*D,T(25));
  In(T(20),V,w,i);In(T(21),WG,w,i);Mul(T(14),T(19),T(21),D);VB();Out(DV,w,i,T(14));
  Mul(T(14),T(19),T(20),D);VB();Out(DWG,w,i,T(14));Out(DB,w,i,T(24));
  for(uint32_t which=0;which<2;++which){
   uint32_t input=which?KRSTD:QRSTD, grad=which?23:22, value=which?1:0;
   if(p.input[input].address){
    Mul(T(14),T(value),T(grad),D);VB();ReduceSum(T(32),T(14),T(31),D);VB();ScalarReady();
    float dot=T(32).GetValue(0);Muls(T(14),T(value),dot,D);VB();Sub(T(grad),T(grad),T(14),D);VB();
    Load(T(32),p.input[input],TokenOffset(p.input[input],w,i),1);ScalarReady();Muls(T(grad),T(grad),T(32).GetValue(0),D);VB();
   }
  }
  Out(DQ,w,i,T(22));Out(DK,w,i,T(23));
 }
 // Add state contraction to this half's gate tail. Scalar writes have a
 // separate S->V fence, so a cross-core notification cannot hide a UB hazard.
 for(uint32_t k=sub*(D/2);k<(sub+1)*(D/2);++k){
  LoadWs(T(29),p.s+w.id*Tile::state+k*D);LoadWs(T(30),DS(w,bank)+k*D);
  Mul(T(29),T(29),T(30),D);VB();ReduceSum(T(32),T(29),T(31),D);VB();ScalarReady();
  T(26).SetValue(k,T(26).GetValue(k)+T(28).GetValue(k)*T(32).GetValue(0));
  SetFlag<HardEvent::S_V>(EVENT_ID6);WaitFlag<HardEvent::S_V>(EVENT_ID6);
 }
 SetFlag<HardEvent::S_MTE3>(EVENT_ID6);WaitFlag<HardEvent::S_MTE3>(EVENT_ID6);
 StoreWs(bank+Tile::TAIL+sub*D,T(26));
#if CATLASS_ARCH == 3510
 // The cube releases both AIVs after both partial gate tails reach GM.
 NotifyCube(6);
 WaitCube(7);
#else
 CrossCoreSetFlag<1,PIPE_MTE3>(10);CrossCoreWaitFlag(10);
#endif
 if(sub!=0)return;
 LoadWs(T(33),bank+Tile::TAIL);LoadWs(T(26),bank+Tile::TAIL+D);Add(T(33),T(33),T(26),D);VB();
 Zero(T(37));Zero(T(38));
 for(uint32_t reverse=0;reverse<w.rows;++reverse){
  uint32_t i=w.rows-1-reverse;
  LoadWs(T(25),bank+Tile::DGLOCAL+i*D);Add(T(33),T(33),T(25),D);VB();
  if(p.gateMode!=2){Out(DG,w,i,T(33));continue;}
  RawStep(T(41),w,i); // T34=x, T35=exp(a_log), T41=log gate
  if(p.safe){
   Mul(T(42),T(34),T(35),D);VB();Sigmoid(T(36),T(42));
   Muls(T(39),T(36),-1.0f,D);VB();Adds(T(39),T(39),1.0f,D);VB();
   Mul(T(39),T(39),T(36),D);VB();Mul(T(39),T(39),T(35),D);VB();Muls(T(39),T(39),p.lowerBound,D);VB();
   Mul(T(39),T(39),T(33),D);VB();Mul(T(40),T(39),T(34),D);VB();
  }else{
   Sigmoid(T(36),T(34));Mul(T(39),T(36),T(35),D);VB();Muls(T(39),T(39),-1.0f,D);VB();Mul(T(39),T(39),T(33),D);VB();
   Mul(T(40),T(41),T(33),D);VB();
  }
  Out(DG,w,i,T(39));Add(T(37),T(37),T(39),D);VB();Add(T(38),T(38),T(40),D);VB();
 }
 if(p.gateMode==2){
  StoreWs(p.raw+w.id*(2*D),T(37));Zero(T(32));ReduceSum(T(32),T(38),T(31),D);VB();StoreWs(p.raw+w.id*(2*D)+D,T(32),8);
 }
}

template<uint32_t D> CATLASS_DEVICE void Kernel<D>::RawReduce(){
#if CATLASS_ARCH == 2201
 if constexpr (D == 128) {
  if (TileGradients()) return ReduceTiles();
 }
#endif
 if(sub!=0)return;
 for(uint32_t h=cluster;h<p.heads;h+=p.clusters){
  Zero(T(37));Zero(T(38));
  for(uint32_t seq=0;seq<p.sequences;++seq){
   uint64_t n=meta.GetValue(uint64_t(seq)*4+3),first=meta.GetValue(uint64_t(seq)*4+2)+uint64_t(h)*n;
   for(uint64_t j=0;j<n;++j){
    LoadWs(T(0),p.raw+(first+j)*(2*D));Add(T(37),T(37),T(0),D);VB();
    LoadWs(T(1),p.raw+(first+j)*(2*D)+D,8);Add(T(38),T(38),T(1),8);VB();
   }
  }
  Store(p.output[DALOG],h*p.output[DALOG].strides[0],T(38),1);
  const auto bias=p.output[DBIAS];
  if(bias.address)Store(bias,uint64_t(h)*(bias.rank==1?p.keyDim:bias.strides[0]),T(37),p.keyDim);
 }
}
