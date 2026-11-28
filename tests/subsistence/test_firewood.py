"""Firewood, cooking, and raw-food nutrition tests."""

from copy import deepcopy

import pytest

from worlds.subsistence.world import CONFIG, SubsistenceWorld


def firewood_config(**overrides) -> dict:
    config = deepcopy(CONFIG)
    config["SIMULATION"].update({"AGENTS": 1, "RANDOM_SEED": 7})
    config["COMMONS"]["SCALE_WITH_AGENTS"] = False
    config["FEATURES"]["FIREWOOD"] = True
    config["FEATURES"]["TRADE"] = False
    for section, values in overrides.items():
        config[section].update(values)
    return config


def food_world(**overrides) -> SubsistenceWorld:
    world = SubsistenceWorld(firewood_config(**overrides))
    world.initialize_agents()
    return world


def eat(world: SubsistenceWorld, agent, *, berries: int = 1) -> None:
    world._reset_iteration_state()
    agent.berries = berries
    world._eat_all()


def test_one_cooked_berry_makes_a_full_meal():
    world = food_world(FIREWOOD={"DAYS_PER_WOOD": 2})
    agent = world.agents[0]
    agent.health = 3
    agent.wood = 1
    agent.fire_days_remaining = 1

    eat(world, agent, berries=1)

    assert agent.meals_eaten == 1
    assert agent.unmet_food == 0
    assert agent.health == 4
    assert agent.wood == 1
    assert agent.fire_days_remaining == 0
    assert world._last_firewood_burned == 0

    # The fire has gone out, so the next cooked meal burns the only block.
    agent.health = 3
    eat(world, agent, berries=1)

    assert agent.unmet_food == 0
    assert agent.health == 4
    assert agent.wood == 0
    assert agent.fire_days_remaining == 1
    assert world._last_firewood_burned == 1
    assert world.firewood_log[-1]["agent"] == agent.id


def test_raw_berries_need_two_and_one_short_costs_health():
    world = food_world()
    agent = world.agents[0]
    agent.wood = 0
    agent.fire_days_remaining = 0

    # One raw berry is only half a meal.
    agent.health = 3
    eat(world, agent, berries=1)
    assert agent.meals_eaten == 1
    assert agent.unmet_food == 1
    assert agent.health == 2
    assert world._last_raw_meals == 1

    # Two raw berries are a full meal, but they cost one berry more than a
    # cooked meal.
    agent.health = 3
    eat(world, agent, berries=2)
    assert agent.meals_eaten == 2
    assert agent.unmet_food == 0
    assert agent.health == 4
    assert world._last_raw_meals == 1


def test_one_block_keeps_the_fire_for_two_days():
    world = food_world(FIREWOOD={"DAYS_PER_WOOD": 2})
    agent = world.agents[0]
    agent.wood = 3
    agent.fire_days_remaining = 0
    agent.health = 4

    meals = []
    for _ in range(5):
        eat(world, agent, berries=2)
        meals.append(agent.meals_eaten)
        agent.health = 4

    # Burns on days 1, 3, and 5; days 2 and 4 use the same fire. A cooked
    # meal needs only one berry, so the second berry is left over each day.
    assert world._last_firewood_burned == 1
    assert len(world.firewood_log) == 3
    assert agent.wood == 0
    assert meals == [1, 1, 1, 1, 1]


def test_firewood_creates_a_standing_wood_buyer():
    world = food_world(
        SIMULATION={"AGENTS": 2},
        FEATURES={"STORAGE": False, "SPOILAGE": False, "FIREWOOD": True},
    )
    seller, buyer = world.agents
    seller.wood_skill = 1.4
    seller.berry_skill = 0.4
    seller.wood = 1
    buyer.wood_skill = 0.5
    buyer.berry_skill = 1.4
    buyer.wood = 0
    buyer.berries = 10

    # Without storage, wood's only use is the hearth, so the buyer wants one.
    assert world._target_wood(buyer) == 1
    beliefs = {seller.id: 5.0, buyer.id: 5.0}
    _, buyers = world._wood_market_plan([seller, buyer], beliefs)
    assert [entry for entry in buyers if entry["agent"] is buyer]
    assert buyers[0]["qty"] == 1


def test_firewood_can_be_disabled():
    world = food_world(FEATURES={"FIREWOOD": False})
    agent = world.agents[0]
    agent.health = 3
    agent.wood = 0
    agent.fire_days_remaining = 0

    eat(world, agent, berries=2)

    assert agent.meals_eaten == 2
    assert agent.unmet_food == 0
    assert agent.health == 4
    assert agent.wood == 0
    assert world._last_firewood_burned == 0
    assert world._last_raw_meals == 0


def test_firewood_settings_are_validated():
    with pytest.raises(ValueError, match="DAYS_PER_WOOD"):
        SubsistenceWorld(firewood_config(FIREWOOD={"DAYS_PER_WOOD": 0}))
    with pytest.raises(ValueError, match="RAW_NUTRITION_PER_BERRY"):
        SubsistenceWorld(
            firewood_config(FIREWOOD={"RAW_NUTRITION_PER_BERRY": 0})
        )
    with pytest.raises(ValueError, match="COOKED_NUTRITION_PER_BERRY"):
        SubsistenceWorld(
            firewood_config(
                FIREWOOD={
                    "RAW_NUTRITION_PER_BERRY": 2,
                    "COOKED_NUTRITION_PER_BERRY": 1,
                }
            )
        )
