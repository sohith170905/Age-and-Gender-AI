from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).parent.parent / "app.py")


def test_full_navigation_sequence_and_card_buttons():
    """Verify all navigation routes, sub-navigation, and dashboard card buttons.
    
    Guarantees no StreamlitWidgetAlreadyInstantiatedError or duplicate key exceptions.
    """
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    # Enter Guest mode if welcome screen is active
    if at.button(key="auth_continue_guest"):
        at.button(key="auth_continue_guest").click().run()

    assert len(at.exception) == 0, f"Exception on startup: {at.exception}"

    # Required sequence: Home -> Analyze -> Home -> Emotion -> Camera -> History -> Settings -> About AI -> Home
    sequence = [
        "🏠 Home",
        "🔍 Analyze",
        "🏠 Home",
        "🎭 Facial Emotion Detection",
        "📷 Live Camera",
        "🕘 History",
        "⚙️ Settings",
        "ℹ️ About AI",
        "🏠 Home",
    ]

    for target in sequence:
        at.sidebar.radio(key="navigation_page").set_value(target).run()
        assert len(at.exception) == 0, f"Exception navigating to {target}: {at.exception}"
        assert at.sidebar.radio(key="navigation_page").value == target

    # --- Test Dashboard Feature Card Buttons ---
    # 1. Analyze Single
    at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
    assert len(at.exception) == 0
    at.button(key="btn_fc_single").click().run()
    assert len(at.exception) == 0, f"Exception on btn_fc_single: {at.exception}"
    assert at.sidebar.radio(key="navigation_page").value == "🔍 Analyze"
    assert at.sidebar.radio(key="analysis_mode").value == "Single Person"

    # 2. Analyze Group
    at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
    assert len(at.exception) == 0
    at.button(key="btn_fc_group").click().run()
    assert len(at.exception) == 0, f"Exception on btn_fc_group: {at.exception}"
    assert at.sidebar.radio(key="navigation_page").value == "🔍 Analyze"
    assert at.sidebar.radio(key="analysis_mode").value == "Group Analysis"

    # 3. Detect Emotions
    at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
    assert len(at.exception) == 0
    at.button(key="btn_fc_emotion").click().run()
    assert len(at.exception) == 0, f"Exception on btn_fc_emotion: {at.exception}"
    assert at.sidebar.radio(key="navigation_page").value == "🎭 Facial Emotion Detection"

    # 4. Open Camera
    at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
    assert len(at.exception) == 0
    at.button(key="btn_fc_camera").click().run()
    assert len(at.exception) == 0, f"Exception on btn_fc_camera: {at.exception}"
    assert at.sidebar.radio(key="navigation_page").value == "📷 Live Camera"

    # Verify the 2 standalone hero buttons are completely removed
    at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
    assert len(at.exception) == 0
    active_button_keys = [b.key for b in at.button]
    assert "home_hero_analyze_btn" not in active_button_keys, "home_hero_analyze_btn must be removed"
    assert "home_hero_camera_btn" not in active_button_keys, "home_hero_camera_btn must be removed"


def test_repeated_navigation_cycles():
    """Verify stability over repeated navigation cycles without state leakage or loops."""
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    if at.button(key="auth_continue_guest"):
        at.button(key="auth_continue_guest").click().run()

    for cycle in range(3):
        # Home -> Analyze Single -> Analyze Group -> Emotion -> Camera -> Home
        at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
        assert len(at.exception) == 0

        at.button(key="btn_fc_single").click().run()
        assert len(at.exception) == 0
        assert at.sidebar.radio(key="navigation_page").value == "🔍 Analyze"
        assert at.sidebar.radio(key="analysis_mode").value == "Single Person"

        at.sidebar.radio(key="analysis_mode").set_value("Group Analysis").run()
        assert len(at.exception) == 0
        assert at.sidebar.radio(key="analysis_mode").value == "Group Analysis"

        at.sidebar.radio(key="navigation_page").set_value("🎭 Facial Emotion Detection").run()
        assert len(at.exception) == 0

        at.sidebar.radio(key="navigation_page").set_value("📷 Live Camera").run()
        assert len(at.exception) == 0

        at.sidebar.radio(key="navigation_page").set_value("🏠 Home").run()
        assert len(at.exception) == 0
