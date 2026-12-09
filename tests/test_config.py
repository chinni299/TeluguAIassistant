from app.config import PROJECT_ROOT, Settings


def test_settings_defaults():
    cfg = Settings()
    assert cfg.app_name == "Telugu AI Call Assistant"
    assert cfg.audio_sample_rate == 16000
    assert cfg.audio_channels == 1
    assert cfg.owner_name == "నాయుడు"
    assert PROJECT_ROOT.exists()
