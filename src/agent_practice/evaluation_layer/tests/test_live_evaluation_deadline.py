"""仅验证启动参数，不读取凭据或发送真实请求。"""

import sys
from unittest.mock import patch

import pytest

from agent_practice.runtime import run_live_evaluation


def test_unrestricted_without_deadline_reaches_configuration():
    with patch.object(sys, "argv", ["run_live_evaluation", "--unrestricted"]), \
         patch("dotenv.dotenv_values", side_effect=RuntimeError("configuration_boundary")):
        with pytest.raises(RuntimeError, match="configuration_boundary"):
            run_live_evaluation.main()


@pytest.mark.parametrize("deadline", ["0", "nan", "inf"])
def test_explicit_invalid_deadline_stops_before_configuration(deadline):
    with patch.object(sys, "argv", ["run_live_evaluation", "--unrestricted", "--deadline-unix", deadline]), \
         patch("dotenv.dotenv_values", side_effect=AssertionError("不能读取凭据")):
        with pytest.raises(SystemExit) as stopped:
            run_live_evaluation.main()
        assert stopped.value.code == 2
