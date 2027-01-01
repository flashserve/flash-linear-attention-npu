// Copyright (c) 2026 Tianjin University, Ltd. BSD-3-Clause.
// Included inside FlashKdaCp by c0.h. Keep declaration order.
template<HardEvent Event>
__aicore__ inline void Fence(TPipe& pipe)
{
    const auto id = pipe.AllocEventID<Event>();
    SetFlag<Event>(id);
    WaitFlag<Event>(id);
    pipe.ReleaseEventID<Event>(id);
}
