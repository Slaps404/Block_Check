import pytest

from test_debug_snap import _FakeCamera, _illumination, _neutral, _runtime
from session.console import dispatch


@pytest.mark.parametrize('light', ['led', 'backlight', 'neutral'])
@pytest.mark.parametrize('fail', [False, True])
def test_selected_snap_light_and_cleanup(tmp_path, light, fail):
    illumination = _illumination(neutral_oblique=_neutral())
    illumination.backlight_on()
    before = illumination.status()

    class Camera(_FakeCamera):
        def capture_still(self, path, **kwargs):
            state = illumination.status()
            assert state.logical_output == (light == 'led')
            assert bool(state.backlight_brightness) == (light == 'backlight')
            assert state.neutral_oblique_logical_output == (light == 'neutral')
            if fail:
                raise RuntimeError('camera failed')
            super().capture_still(path, **kwargs)

    with _runtime(tmp_path, Camera(), illumination=illumination) as runtime:
        if fail:
            with pytest.raises(RuntimeError, match='camera failed'):
                dispatch(runtime, 'snap_lit', light, 'snap_angles', '', '', '', '')
        else:
            assert dispatch(runtime, 'snap_lit', light, 'snap_angles',
                            '', '', '', '').startswith('Saved:')
        after = illumination.status()
        assert after.logical_output is False
        assert after.neutral_oblique_logical_output is False
        assert after.backlight_brightness == before.backlight_brightness
        assert after.mode == before.mode
