"""Season, commons-scaling, and compact-replay tests."""

from copy import deepcopy

import pytest

from worlds.subsistence.replay import (
    AGENT_STATE_FIELDS,
    build_replay,
    decode_tick_agents,
    validate_replay,
)
from worlds.subsistence.world import CONFIG, SubsistenceWorld


def make_config(**simulation) -> dict:
    config = deepcopy(CONFIG)
    config["SIMULATION"].update({"AGENTS": 4, "RANDOM_SEED": 7, **simulation})
    config["COMMONS"]["SCALE_WITH_AGENTS"] = False
    config["SEASONS"]["ENABLED"] = False
    return config


def season_world(**simulation) -> SubsistenceWorld:
    config = make_config(**simulation)
    config["SEASONS"] = {
        "ENABLED": True,
        "LENGTH": 45,
        "CYCLE": [
            {"NAME": "spring", "BERRY_REGEN": 1.0, "WOOD_REGEN": 1.0},
            {"NAME": "winter", "BERRY_REGEN": 0.0, "WOOD_REGEN": 1.0},
        ],
    }
    config["COMMONS"]["BERRIES"].update(
        {
            "INITIAL": 100,
            # A large capacity keeps the stock below its ceiling, so the
            # scheduled amount is always the full 20 units.
            "CAPACITY": 10000,
            "REGENERATION": 20.0,
            "REGEN_LAG_DAYS": 3,
        }
    )
    config["COMMONS"]["WOOD"].update(
        {
            "INITIAL": 10,
            "CAPACITY": 10000,
            "REGENERATION": 5.0,
            "REGEN_LAG_DAYS": 0,
        }
    )
    return SubsistenceWorld(config)


def test_berry_growth_lags_three_days_and_stops_in_winter():
    world = season_world(AGENTS=1)
    world.run(94)
    metrics = world.metrics_history

    # A fresh run waits out the lag before its first replacement growth.
    assert [m["commons_regenerated_berries"] for m in metrics[:3]] == [0, 0, 0]
    assert metrics[3]["commons_regenerated_berries"] == 20

    # The first three winter days still receive the last spring growth.
    assert [metrics[i]["season_name"] for i in range(45, 48)] == [
        "winter",
        "winter",
        "winter",
    ]
    assert [metrics[i]["commons_regenerated_berries"] for i in range(45, 48)] == [
        20,
        20,
        20,
    ]
    # Winter schedules zero growth, so the fourth winter day receives nothing.
    assert metrics[48]["season_name"] == "winter"
    assert metrics[48]["commons_regenerated_berries"] == 0
    assert metrics[45]["berry_regen_factor"] == 0.0

    # The first three spring days deliver winter's zero schedules; spring
    # growth arrives on the fourth day.
    assert [metrics[i]["season_name"] for i in range(90, 93)] == [
        "spring",
        "spring",
        "spring",
    ]
    assert [metrics[i]["commons_regenerated_berries"] for i in range(90, 93)] == [
        0,
        0,
        0,
    ]
    assert metrics[93]["season_name"] == "spring"
    assert metrics[93]["commons_regenerated_berries"] == 20

    # Wood regenerates immediately all year.
    assert all(m["commons_regenerated_wood"] == 5 for m in metrics)


def test_season_cycle_wraps_and_numbers_from_one():
    world = season_world(AGENTS=1)

    assert world.season_for(1)["name"] == "spring"
    assert world.season_for(45)["name"] == "spring"
    assert world.season_for(46)["name"] == "winter"
    assert world.season_for(90)["name"] == "winter"
    assert world.season_for(91)["name"] == "spring"
    assert world.season_for(91)["index"] == 0


def test_disabled_seasons_keep_steady_regeneration():
    config = make_config(AGENTS=1)
    config["COMMONS"]["BERRIES"].update(
        {
            "INITIAL": 100,
            "CAPACITY": 1000,
            "REGENERATION": 20.0,
            "REGEN_LAG_DAYS": 0,
        }
    )
    world = SubsistenceWorld(config)
    world.run(3)

    assert world.season_for(1)["name"] == "temperate"
    assert all(
        metrics["commons_regenerated_berries"] == 20
        for metrics in world.metrics_history
    )


def test_delayed_replenishment_matches_a_ten_percent_pick():
    config = make_config(AGENTS=1)
    config["COMMONS"]["BERRIES"].update(
        {
            "INITIAL": 1000,
            "CAPACITY": 1000,
            "REGENERATION": 100.0,
            "REGEN_LAG_DAYS": 3,
        }
    )
    world = SubsistenceWorld(config)
    world.initialize_agents()

    for day in range(1, 5):
        world._current_iteration = day
        world._regenerate_commons()
        # Pick 10% of capacity after the day's arrivals.
        world.commons_berries -= 100
        world._schedule_regeneration()

    # By the close of day 3 the stock is 70%. Day 4 delivers day 1's
    # replacement and the day's pick cancels it, so the stock is still 70%.
    assert world.commons_berries == 700
    assert world._last_regenerated_berries == 100
    assert world._last_scheduled_berries == 100


def test_regen_lag_must_be_a_non_negative_whole_number():
    config = make_config(AGENTS=1)
    config["COMMONS"]["BERRIES"]["REGEN_LAG_DAYS"] = -1
    with pytest.raises(ValueError, match="REGEN_LAG_DAYS"):
        SubsistenceWorld(config)


def test_commons_scales_with_village_size():
    config = make_config(AGENTS=20)
    config["COMMONS"]["SCALE_WITH_AGENTS"] = True
    config["COMMONS"]["REFERENCE_AGENTS"] = 10
    world = SubsistenceWorld(config)
    world.initialize_agents()

    assert world.initial_commons_berries == 5200
    assert world.commons_settings["berries"]["capacity"] == 5200
    assert world.commons_settings["berries"]["regeneration"] == pytest.approx(520)
    assert world.commons_settings["berries"]["regen_lag_days"] == 3
    assert world.initial_commons_wood == 160
    assert world.commons_settings["wood"]["regeneration"] == pytest.approx(2)


def test_commons_scaling_can_be_disabled():
    config = make_config(AGENTS=20)
    config["COMMONS"]["SCALE_WITH_AGENTS"] = False
    world = SubsistenceWorld(config)
    world.initialize_agents()

    assert world.initial_commons_berries == 2600
    assert world.initial_commons_wood == 80


def test_replay_meta_records_seasons_and_commons_scale():
    config = make_config(AGENTS=4)
    config["SEASONS"]["ENABLED"] = True
    config["COMMONS"]["SCALE_WITH_AGENTS"] = True
    world = SubsistenceWorld(config)
    world.run(3)

    replay = build_replay(world)

    assert replay["meta"]["seasons"]["enabled"] is True
    assert replay["meta"]["seasons"]["length"] == 45
    assert replay["meta"]["commons"]["scale_with_agents"] is True
    assert replay["meta"]["commons"]["settings"]["berries"]["initial"] == 1040
    assert replay["meta"]["commons"]["settings"]["berries"]["regen_lag_days"] == 3
    tick = replay["ticks"][1]
    assert tick["metrics"]["season_name"] == "spring"
    assert tick["metrics"]["berry_regen_factor"] == pytest.approx(1.0)
    assert "commons_scheduled_berries" in tick["metrics"]
    assert "commons_pending_berries" in tick["metrics"]


def test_compact_rows_decode_back_to_named_states():
    world = SubsistenceWorld(make_config(AGENTS=3))
    world.run(2)

    replay = build_replay(world)

    assert replay["schema_version"] == 3
    for tick in replay["ticks"]:
        for row in tick["agents"]:
            assert isinstance(row, list)
            assert len(row) == len(AGENT_STATE_FIELDS)

    states = decode_tick_agents(replay["ticks"][1])
    assert len(states) == 3
    for state in states:
        assert set(state) == set(AGENT_STATE_FIELDS)
        assert isinstance(state["alive"], bool)
        assert isinstance(state["berries"], int)
        assert isinstance(state["price_belief"], float)


def test_validator_rejects_a_short_agent_row():
    world = SubsistenceWorld(make_config(AGENTS=2))
    world.run(1)

    replay = build_replay(world)
    replay["ticks"][1]["agents"][0] = replay["ticks"][1]["agents"][0][:-1]

    with pytest.raises(ValueError, match="fields per agent state"):
        validate_replay(replay)


def test_version_two_replays_still_validate():
    world = SubsistenceWorld(make_config(AGENTS=2))
    world.run(1)

    replay = build_replay(world)
    replay["schema_version"] = 2
    del replay["meta"]["agent_state_fields"]
    for tick in replay["ticks"]:
        tick["agents"] = decode_tick_agents(tick)

    validate_replay(replay)
    assert decode_tick_agents(replay["ticks"][0])[0]["id"] == "agent-001"
