import pytest

import LunaEquivariance as lunaeq


@pytest.mark.parametrize(
    "namespace,operator,e3nn_operator",
    [(lunaeq.o3, "Linear", "TensorProduct"), (lunaeq.nn, "Gate", "BatchNorm")],
)
def test_operator_namespace_exports(namespace, operator, e3nn_operator):
    assert getattr(namespace, operator) is getattr(lunaeq, operator)
    assert operator in namespace.__all__
    assert e3nn_operator not in namespace.__all__
    assert e3nn_operator not in dir(namespace)
    with pytest.raises(AttributeError):
        getattr(namespace, e3nn_operator)
