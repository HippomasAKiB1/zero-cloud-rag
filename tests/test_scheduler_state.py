"""Unit tests for the four-state model residency lifecycle state machine."""

import pytest

from zerocloud.scheduler.state import (
    InvalidStateTransitionError,
    ManagedModel,
    ModelState,
)


def test_initial_state_is_cold():
    model = ManagedModel(
        model_id="qwen2.5-1.5b",
        model_kind="generator",
        weight_size_mb=1065.56,
        vram_footprint_mb=1742.39,
    )
    assert model.state == ModelState.COLD
    assert model.to_dict()["state"] == "COLD"
    assert not model.to_dict()["is_active_on_gpu"]


def test_legal_transitions_lifecycle():
    loaded = False
    unloaded = False

    def mock_loader():
        nonlocal loaded
        loaded = True
        return {"handle": "active_model_tensor"}

    def mock_unloader(inst):
        nonlocal unloaded
        unloaded = True

    model = ManagedModel(
        model_id="florence-2-large",
        model_kind="parser",
        weight_size_mb=1540.0,
        vram_footprint_mb=2355.71,
        loader_fn=mock_loader,
        unloader_fn=mock_unloader,
    )

    # COLD -> WARM_RAM
    t1 = model.transition_to(ModelState.WARM_RAM)
    assert model.state == ModelState.WARM_RAM
    assert t1 >= 0.0

    # WARM_RAM -> HOT_VRAM
    t2 = model.transition_to(ModelState.HOT_VRAM)
    assert model.state == ModelState.HOT_VRAM
    assert loaded
    assert t2 >= 0.0
    assert model.instance == {"handle": "active_model_tensor"}
    assert model.to_dict()["is_active_on_gpu"]

    # HOT_VRAM -> SLEEPING
    t3 = model.transition_to(ModelState.SLEEPING)
    assert model.state == ModelState.SLEEPING
    assert unloaded
    assert t3 >= 0.0
    assert model.instance is None

    # SLEEPING -> HOT_VRAM
    loaded = False
    t4 = model.transition_to(ModelState.HOT_VRAM)
    assert model.state == ModelState.HOT_VRAM
    assert loaded
    assert t4 >= 0.0

    # HOT_VRAM -> COLD
    t5 = model.transition_to(ModelState.COLD)
    assert model.state == ModelState.COLD
    assert t5 >= 0.0
    assert model.instance is None


def test_direct_disk_to_vram_and_evict_to_ram():
    model = ManagedModel(
        model_id="qwen2.5-1.5b",
        model_kind="generator",
        weight_size_mb=1065.56,
        vram_footprint_mb=1742.39,
    )

    # COLD -> HOT_VRAM
    model.transition_to(ModelState.HOT_VRAM)
    assert model.state == ModelState.HOT_VRAM

    # HOT_VRAM -> WARM_RAM
    model.transition_to(ModelState.WARM_RAM)
    assert model.state == ModelState.WARM_RAM

    # WARM_RAM -> COLD
    model.transition_to(ModelState.COLD)
    assert model.state == ModelState.COLD


def test_illegal_transitions_raise_error():
    model = ManagedModel(
        model_id="florence-2-large",
        model_kind="parser",
        weight_size_mb=1540.0,
        vram_footprint_mb=2355.71,
    )

    # COLD -> SLEEPING (illegal: must go through HOT_VRAM first)
    with pytest.raises(InvalidStateTransitionError):
        model.transition_to(ModelState.SLEEPING)

    model.transition_to(ModelState.WARM_RAM)

    # WARM_RAM -> SLEEPING (illegal: cannot sleep without being HOT)
    with pytest.raises(InvalidStateTransitionError):
        model.transition_to(ModelState.SLEEPING)

    model.transition_to(ModelState.HOT_VRAM)
    model.transition_to(ModelState.SLEEPING)

    # SLEEPING -> WARM_RAM (illegal: sleeping models wake to HOT_VRAM or purge to COLD)
    with pytest.raises(InvalidStateTransitionError):
        model.transition_to(ModelState.WARM_RAM)


def test_idempotent_transitions_are_no_op():
    counter = 0

    def counter_loader():
        nonlocal counter
        counter += 1
        return "active"

    model = ManagedModel(
        model_id="test_model",
        model_kind="generator",
        weight_size_mb=500.0,
        vram_footprint_mb=1000.0,
        loader_fn=counter_loader,
    )

    # Initial load
    model.transition_to(ModelState.HOT_VRAM)
    assert counter == 1

    # Idempotent call to HOT_VRAM
    t = model.transition_to(ModelState.HOT_VRAM)
    assert t == 0.0
    assert counter == 1
    assert model.state == ModelState.HOT_VRAM
