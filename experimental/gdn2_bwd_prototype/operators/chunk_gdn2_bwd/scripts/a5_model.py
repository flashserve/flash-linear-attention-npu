"""Ascend950 storage and direct-edge choices, independently derived from 3510 APIs."""
from pathlib import Path
import json

OP=Path(__file__).resolve().parents[1]
A5=OP/'a5'
# Immediate C->V consumers: (producer, consumer, name, full logical payload KiB).
# dY's positive intermediate uses the direct slot; its negative value still needs GM.
DIRECT_EDGES=[(3,4,'RS',32),(5,6,'state_update',64),(10,11,'interR',32),
              (12,13,'Ystate',64),(15,16,'dY',32),(17,18,'dAerase',16)]
REGIONS={
 'E':(0,32),'Z':(32,64),'Qg':(64,96),'Kt':(96,128),'dO32':(128,160),
 'state_base':(160,224),'Qstate':(224,288),'dY':(288,320),'dZ':(320,352),
 'E0':(352,384),'dAwrite':(384,400),'dA':(400,416),'J':(416,432),'D':(432,448),
 'F':(448,480),'X_local':(480,496),'Q0_local':(496,528),'dR_local':(528,560),
 'dSnext_local':(560,624),'dG':(624,656),'tail_partials':(656,657),
 'A32':(657,673),'G':(673,705)
}
BANK_BYTES=768*1024
CAPACITY_KIB={'UB':248,'L1':512,'L0A':64,'L0B':64,'L0C':256,'FixBuf':16}
LIVE_KIB={'UB':232,'L1':64,'L0A':16,'L0B':16,'L0C':32,'FixBuf':0}
UB_REGIONS={'cv_rx_ping':(0,8),'cv_rx_pong':(8,16),'dma_ping':(16,48),'dma_pong':(48,80),
 'resident':(80,112),'accumulator':(112,144),'scan_output':(144,176),'temporary':(176,200),
 'spill_reservation':(200,232)}

def resource_report():
    for regions,limit in ((REGIONS,768),(UB_REGIONS,248)):
        values=sorted(regions.values())
        assert all(a[1]<=b[0] for a,b in zip(values,values[1:]))
        assert max(v[1] for v in values)<=limit
    assert all(LIVE_KIB[k]<=CAPACITY_KIB[k] for k in LIVE_KIB)
    return dict(architecture='ascend950',kind='design allocation, not device validation',
      bank_bytes=BANK_BYTES,bank_regions_KiB=REGIONS,ub_regions_KiB=UB_REGIONS,
      capacity_KiB=CAPACITY_KIB,live_or_reserved_KiB=LIVE_KIB,
      register_plan={'vector_reg_upper_target':24,'bytes_per_vector_reg':256,
                     'logical_live_bytes':6144,'mask_reg_target':4,
                     'compiler_verified':False,'spill_UB_reservation_bytes':32768},
      direct_edges=[dict(producer=f'S{p}',consumer=f'S{c}',name=n,payload_bytes=k*1024,
                        avoided_gm_request_bytes=2*k*1024) for p,c,n,k in DIRECT_EDGES],
      avoided_gm_requests_per_chunk_bytes=2*sum(k for p,c,n,k in DIRECT_EDGES)*1024,
      cv_payload_per_chunk_bytes=sum(k for p,c,n,k in DIRECT_EDGES)*1024,
      caveat='GM request reduction is not equal to HBM traffic or latency reduction; register/spill and actual capacities require target compiler/device.')

if __name__=='__main__':
    out=A5/'docs/evidence/resource-model.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(resource_report(),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'bank_KiB':BANK_BYTES//1024,'avoided_gm_requests_per_chunk_KiB':480,'UB_reserved_KiB':232}))
