from detection.ml_detector import ContextModel, synthetic_lines


def test_finds_name_and_survives_save_and_load(tmp_path):
    model = ContextModel.train(synthetic_lines(3000, seed=1))
    model.save(tmp_path / "m.npz")
    found = ContextModel.load(tmp_path / "m.npz").detect("Patient Name : Priya Sharma")
    assert [(d.entity_type, d.text) for d in found] == [("PERSON", "Priya Sharma")]
