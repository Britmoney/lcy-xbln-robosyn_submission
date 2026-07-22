import openpi.training.config as _config


def test_click_bell_lora_retains_step_curve_checkpoints():
    config = _config.get_config("pi05_click_bell_sim_lora")

    assert config.max_to_keep == 4
