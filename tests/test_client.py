"""cascade_client tests against a fake CASCADE server (no network).

The fake answers the three endpoints the real server has; result archives
are built here from RDKit molecules in the server's format (see the module
docstring of cascade_client).
"""

import io
import json
import os
import sys
import tarfile
import urllib.error
import urllib.parse

import pytest

pytest.importorskip("rdkit")
from rdkit import Chem  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nmr_predictor_cascade import cascade_client as cc  # noqa: E402


# ---------------------------------------------------------------------------
# Fake server
# ---------------------------------------------------------------------------


def make_archive(server_mol, shifts, confidence="High", n_conformers=1):
    """A result .tar.gz: ``shifts`` maps 0-based server atom index -> ppm."""
    weighted = io.StringIO()
    weighted.write(",mol_id,atom_index,Shift,Confidence\n")
    for row, (idx, ppm) in enumerate(sorted(shifts.items())):
        weighted.write(f"{row},0,{idx + 1},{ppm},{confidence}\n")

    per_conf = io.StringIO()
    per_conf.write(",atom_index,cf_id,mol_id,relative_E,predicted,b_weight\n")
    row = 0
    for cf in range(n_conformers):
        for idx, ppm in sorted(shifts.items()):
            per_conf.write(f"{row},{idx + 1},{cf},0,0.0,{ppm},{1.0 / n_conformers}\n")
            row += 1

    sdf = Chem.MolToMolBlock(server_mol) + "$$$$\n"
    files = {
        "weighted_shift.csv": weighted.getvalue(),
        "conformers_shift.csv": per_conf.getvalue(),
        "conformers.sdf": sdf,
    }
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name, text in files.items():
            data = text.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeServer:
    """Callable with urlopen's signature; records every request."""

    def __init__(self, archive=b"", polls_running=0, status="<html>done</html>", submit_reply=None):
        self.archive = archive
        self.polls_left = polls_running
        self.status = status
        self.submit_reply = submit_reply or {"message": "queued", "task_id": "task42"}
        self.requests = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        url = request.full_url
        if "/predict_NMR_" in url:
            return _Response(json.dumps(self.submit_reply).encode())
        if "/check_task/" in url:
            if self.polls_left > 0:
                self.polls_left -= 1
                return _Response(b'"running"')
            return _Response(self.status.encode())
        if "/download/" in url:
            return _Response(self.archive)
        raise AssertionError(f"unexpected URL {url}")


def _client(server, **kwargs):
    return cc.CascadeClient(opener=server, sleep=lambda s: None, **kwargs)


def _embedded(smiles, seed=3):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=seed)
    return mol


# ---------------------------------------------------------------------------
# HTTP steps
# ---------------------------------------------------------------------------


def test_submit_posts_smiles_and_type():
    server = FakeServer()
    assert _client(server).submit("CCO", "13C") == "task42"
    request = server.requests[0]
    assert request.full_url == "https://nova.chem.colostate.edu/v2/cascade/predict_NMR_C/"
    assert request.get_method() == "POST"
    assert urllib.parse.parse_qs(request.data.decode()) == {"smiles": ["CCO"], "type_": ["C"]}


def test_submit_1h_uses_the_h_queue():
    server = FakeServer()
    _client(server).submit("CCO", "1H")
    assert server.requests[0].full_url.endswith("/predict_NMR_H/")


def test_submit_rejected_molecule():
    server = FakeServer(submit_reply={"message": "not allowed", "task_id": None})
    with pytest.raises(cc.CascadeError, match="did not accept"):
        _client(server).submit("[U]", "13C")


def test_submit_unknown_nucleus():
    with pytest.raises(cc.CascadeError, match="Unsupported nucleus"):
        _client(FakeServer()).submit("CCO", "19F")


def test_custom_server_url():
    server = FakeServer()
    cc.CascadeClient(server="http://localhost:8000/", opener=server).submit("C", "13C")
    assert server.requests[0].full_url == "http://localhost:8000/v2/cascade/predict_NMR_C/"


def test_wait_polls_until_done():
    server = FakeServer(polls_running=3)
    sleeps = []
    client = cc.CascadeClient(opener=server, sleep=sleeps.append, poll_interval=0.5)
    client.wait("task42")
    assert len(sleeps) == 3 and sleeps[0] == 0.5
    assert "task_id=task42" in server.requests[-1].full_url


def test_wait_reports_failed_job():
    with pytest.raises(cc.CascadeError, match="could not find conformers"):
        _client(FakeServer(status='"Error1"')).wait("task42")


def test_wait_times_out():
    ticks = iter(range(0, 10000, 100))
    client = cc.CascadeClient(
        opener=FakeServer(polls_running=10**6),
        sleep=lambda s: None,
        clock=lambda: next(ticks),
        job_timeout=250,
    )
    with pytest.raises(cc.CascadeError, match="did not finish"):
        client.wait("task42")


def test_wait_can_be_cancelled():
    with pytest.raises(cc.Cancelled):
        _client(FakeServer(polls_running=5)).wait("task42", is_cancelled=lambda: True)


def test_network_errors_become_cascade_errors():
    def offline(request, timeout):
        raise urllib.error.URLError("no route to host")

    with pytest.raises(cc.CascadeError, match="Could not reach"):
        _client(offline).submit("C", "13C")

    def http_500(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 500, "boom", {}, None)

    with pytest.raises(cc.CascadeError, match="HTTP 500"):
        _client(http_500).submit("C", "13C")


def test_download_rejects_garbage():
    with pytest.raises(cc.CascadeError, match="could not be read"):
        _client(FakeServer(archive=b"not a tarball")).download("task42")


def test_download_requires_both_files():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        info = tarfile.TarInfo("weighted_shift.csv")
        info.size = 0
        archive.addfile(info, io.BytesIO(b""))
    with pytest.raises(cc.CascadeError, match="missing"):
        _client(FakeServer(archive=buf.getvalue())).download("task42")


# ---------------------------------------------------------------------------
# Parsing and mapping
# ---------------------------------------------------------------------------


def test_parse_weighted_shifts():
    text = ",mol_id,atom_index,Shift,Confidence\n0,0,1,18.22,Moderate\n1,0,2,58.14,High\n"
    assert cc.parse_weighted_shifts(text) == [(0, 18.22, "Moderate"), (1, 58.14, "High")]
    with pytest.raises(cc.CascadeError):
        cc.parse_weighted_shifts(",mol_id,atom_index,Shift,Confidence\n")


def test_map_server_atoms_handles_a_different_atom_order():
    server_mol = _embedded("CCO")  # server: C0 C1 O2
    host = Chem.AddHs(Chem.MolFromSmiles("OCC"))  # host: O0 C1 C2
    mapping = cc.map_server_atoms(server_mol, host)
    assert host.GetAtomWithIdx(mapping[0]).GetDegree() == 4  # CH3 carbon
    assert mapping[2] == 0  # oxygen


def test_map_server_atoms_rejects_another_molecule():
    with pytest.raises(cc.CascadeError, match="does not match"):
        cc.map_server_atoms(_embedded("CCC"), Chem.AddHs(Chem.MolFromSmiles("CCO")))


def test_symmetrize_averages_methyl_protons():
    mol = Chem.AddHs(Chem.MolFromSmiles("CC"))
    classes = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    values = {2: 1.36, 3: 1.14, 4: 1.36}
    out = cc.symmetrize(values, classes)
    assert out[2] == out[3] == out[4] == pytest.approx((1.36 + 1.14 + 1.36) / 3)


def _groups(mol):
    """Heavy atoms of every class that has more than one."""
    groups = {}
    for atom, cls in zip(mol.GetAtoms(), cc.equivalence_classes(mol)):
        if atom.GetAtomicNum() > 1:
            groups.setdefault(cls, set()).add(atom.GetIdx())
    return sorted(sorted(g) for g in groups.values() if len(g) > 1)


@pytest.mark.parametrize(
    "smiles, equivalent",
    [
        # cis and trans to different groups: two signals
        ("CC(C)=CC", []),
        ("CC(C)=NO", []),
        ("CN(C)C=O", []),
        ("CC(=O)N1CCCCC1", []),
        ("CC=C1CCCCC1", []),
        # the second C=C of the ring makes the two halves different
        ("CC(C)=C1CCC(=CC)CC1", []),
        # equal groups at the other end, or fast rotation: one signal
        ("CC(C)=C(C)C", [[0, 2, 4, 5], [1, 3]]),
        ("CC(C)=C1CCC(C)CC1", [[0, 2], [4, 9], [5, 8]]),
        ("CC(C)C", [[0, 2, 3]]),
        ("CC(C)=O", [[0, 2]]),
        ("CC(C)=C=CC", [[0, 2]]),
        ("CN(C)c1ccccc1", [[0, 2], [4, 8], [5, 7]]),
        ("CN(C)C(=O)OC", [[0, 2]]),
        ("Cc1ccc(C)cc1", [[0, 5], [1, 4], [2, 3, 6, 7]]),
    ],
)
def test_equivalence_classes_know_cis_from_trans(smiles, equivalent):
    assert _groups(_embedded(smiles)) == equivalent


def test_equivalence_classes_of_protons():
    mol = _embedded("CC(C)=CC")
    classes = cc.equivalence_classes(mol)
    methyls = [
        {classes[n.GetIdx()] for n in mol.GetAtomWithIdx(c).GetNeighbors() if n.GetAtomicNum() == 1}
        for c in (0, 2, 4)
    ]
    assert [len(m) for m in methyls] == [1, 1, 1]  # a CH3 rotates: one signal
    assert len(set.union(*methyls)) == 3  # but three different CH3

    isobutene = _embedded("C=C(C)C")
    classes = cc.equivalence_classes(isobutene)
    assert len({classes[n.GetIdx()] for n in isobutene.GetAtomWithIdx(0).GetNeighbors()}) == 2


def _on_same_side(mol, idx, near, far, reference):
    """True if ``idx`` on ``near`` is cis to ``reference`` on ``far``."""
    from rdkit.Chem import rdMolTransforms

    return abs(
        rdMolTransforms.GetDihedralDeg(mol.GetConformer(), idx, near, far, reference)
    ) < 90


# ---------------------------------------------------------------------------
# Whole round trip
# ---------------------------------------------------------------------------


def test_predict_13c_round_trip():
    server_mol = _embedded("CCO")
    archive = make_archive(server_mol, {0: 18.22, 1: 58.14}, n_conformers=3)
    host = Chem.AddHs(Chem.MolFromSmiles("OCC"))
    result = cc.predict(host, "13C", opener=FakeServer(archive=archive))

    assert result["nucleus"] == "13C"
    assert result["n_conformers"] == 3
    assert result["task_id"] == "task42"
    by_idx = {item["idx"]: item for item in result["data"]}
    assert by_idx[1]["ppm"] == 58.14 and by_idx[1]["dept"] == "CH2" and by_idx[1]["mult"] == "t"
    assert by_idx[2]["ppm"] == 18.22 and by_idx[2]["j_ch"] == 125.0
    assert all(item["confidence"] == "High" for item in result["data"])


def test_predict_1h_round_trip_with_couplings():
    server_mol = _embedded("CCO")
    # server H order: 3,4,5 on C0; 6,7 on C1; 8 on O (not reported)
    shifts = {3: 1.36, 4: 1.14, 5: 1.36, 6: 3.76, 7: 3.76}
    archive = make_archive(server_mol, shifts)
    host = _embedded("CCO", seed=11)
    result = cc.predict(host, "1H", opener=FakeServer(archive=archive))

    data = result["data"]
    assert len(data) == 5
    methyl = [d for d in data if d["parent_idx"] == 0]
    assert len(methyl) == 3
    assert all(d["ppm"] == pytest.approx(1.2867, abs=1e-3) for d in methyl)  # averaged
    assert all(d["mult"] == "t" and d["j_text"] == "7.0" for d in methyl)
    ch2 = [d for d in data if d["parent_idx"] == 1]
    assert all(d["mult"] == "q" for d in ch2)


def test_predict_without_symmetrizing_keeps_raw_values():
    server_mol = _embedded("CC")
    archive = make_archive(server_mol, {2: 1.0, 3: 2.0, 4: 1.0, 5: 1.0, 6: 1.0, 7: 1.0})
    result = cc.predict(
        Chem.AddHs(Chem.MolFromSmiles("CC")), "1H",
        opener=FakeServer(archive=archive), symmetrize_shifts=False,
    )
    assert sorted(d["ppm"] for d in result["data"]) == [1.0] * 5 + [2.0]


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("averaged", [True, False])
def test_methyls_of_a_prenyl_group_keep_their_own_shifts(seed, averaged):
    """2-Methyl-2-butene: 17.3 ppm cis to the third CH3, 25.7 ppm trans to it."""
    server_mol = _embedded("CC(C)=CC")
    cis, trans = (0, 2) if _on_same_side(server_mol, 0, 1, 3, 4) else (2, 0)
    archive = make_archive(server_mol, {cis: 17.3, trans: 25.7, 1: 131.4, 3: 118.4, 4: 13.4})
    host = _embedded("CC=C(C)C", seed=seed)  # =C is atom 2, its methyls 3 and 4
    result = cc.predict(
        host, "13C", opener=FakeServer(archive=archive), symmetrize_shifts=averaged
    )
    ppm = {item["idx"]: item["ppm"] for item in result["data"]}
    for idx in (3, 4):
        assert ppm[idx] == (17.3 if _on_same_side(host, idx, 2, 1, 0) else 25.7)


def test_equal_sides_of_two_prenyl_groups_are_still_averaged():
    """Phorone has two equivalent (CH3)2C= groups: two methyl signals."""
    server_mol = _embedded("CC(C)=CC(=O)C=C(C)C")
    ends = [((0, 2), 1, 3, 4), ((8, 9), 7, 6, 4)]
    shifts, expected = {}, {}
    for offset, (methyls, near, far, carbonyl) in zip((-0.5, 0.5), ends):
        for idx in methyls:
            base = 20.0 if _on_same_side(server_mol, idx, near, far, carbonyl) else 28.0
            shifts[idx] = base + offset
            expected[idx] = base
    assert sorted(expected.values()) == [20.0, 20.0, 28.0, 28.0]
    archive = make_archive(server_mol, shifts)
    result = cc.predict(server_mol, "13C", opener=FakeServer(archive=archive))
    assert {item["idx"]: item["ppm"] for item in result["data"]} == pytest.approx(expected)


def test_vinyl_protons_get_the_shift_of_their_own_side():
    server_mol = _embedded("C=CC#N")
    protons = [n.GetIdx() for n in server_mol.GetAtomWithIdx(0).GetNeighbors() if n.GetAtomicNum() == 1]
    shifts = {i: 6.1 if _on_same_side(server_mol, i, 0, 1, 2) else 6.2 for i in protons}
    archive = make_archive(server_mol, shifts)
    for seed in (1, 2, 3, 4):
        host = _embedded("N#CC=C", seed=seed)
        result = cc.predict(host, "1H", opener=FakeServer(archive=archive))
        assert len(result["data"]) == 2
        for item in result["data"]:
            cis = _on_same_side(host, item["idx"], 3, 2, 1)
            assert item["ppm"] == (6.1 if cis else 6.2)
            # cis to CN is trans to the third proton
            assert item["j_text"].startswith("17.0" if cis else "10.0")


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_e_and_z_halves_of_one_molecule_do_not_change_places(seed):
    """(2E,5Z)-2,5-Heptadiene: the graph is symmetric, the molecule is not."""
    server_mol = _embedded("C/C=C/C/C=C\\C")
    archive = make_archive(server_mol, {0: 17.9, 2: 128.6, 4: 126.9, 6: 12.8})
    host = _embedded("C/C=C\\C/C=C/C", seed=seed)  # the Z half comes first
    result = cc.predict(host, "13C", opener=FakeServer(archive=archive))
    ppm = {item["idx"]: item["ppm"] for item in result["data"]}
    assert ppm == {0: 12.8, 2: 126.9, 4: 128.6, 6: 17.9}


def test_nuclei_without_a_shift_are_counted():
    server_mol = _embedded("CCO")
    archive = make_archive(server_mol, {0: 18.22})
    result = cc.predict(server_mol, "13C", opener=FakeServer(archive=archive))
    assert result["n_missing"] == 1
    archive = make_archive(server_mol, {3: 1.2, 4: 1.2, 5: 1.2, 6: 3.7})
    result = cc.predict(server_mol, "1H", opener=FakeServer(archive=archive))
    assert result["n_missing"] == 2  # one CH2 proton and the OH


def test_drawing_differs_compares_atoms_bonds_and_charges():
    ethanol = _embedded("CCO")
    assert not cc.drawing_differs(Chem.MolFromSmiles("OCC"), ethanol)
    assert not cc.drawing_differs(None, ethanol)
    assert not cc.drawing_differs(Chem.Mol(), ethanol)
    assert not cc.drawing_differs(Chem.MolFromSmiles("CC=CC"), _embedded("C/C=C/C"))
    assert cc.drawing_differs(Chem.MolFromSmiles("CCN"), ethanol)
    assert cc.drawing_differs(Chem.MolFromSmiles("CC[O-]"), ethanol)


def test_atoms_are_matched_when_the_sides_are_unknown(monkeypatch):
    """No 3D structure for the host: any match is better than none."""
    monkeypatch.setattr(cc.coupling, "ensure_3d", lambda mol: mol)
    host = Chem.AddHs(Chem.MolFromSmiles("CC=C(C)C"))
    mapping = cc.map_server_atoms(_embedded("CC(C)=CC"), host)
    assert mapping[1] == 2 and {mapping[0], mapping[2]} == {3, 4}


def test_flat_drawing_can_still_be_matched():
    server_mol = _embedded("CC(C)=CC")
    archive = make_archive(server_mol, {0: 17.3, 2: 25.7})
    result = cc.predict(
        Chem.MolFromSmiles("CC(C)=CC"), "13C", opener=FakeServer(archive=archive)
    )
    assert sorted(item["ppm"] for item in result["data"]) == [17.3, 25.7]


def test_predict_sends_stereo_read_from_3d():
    """A 3D alkene without stereo flags must still be sent as E."""
    server = FakeServer(archive=make_archive(_embedded("C/C=C/C"), {0: 17.0}))
    host = Chem.AddHs(Chem.MolFromSmiles("C/C=C/C"))
    AllChem.EmbedMolecule(host, randomSeed=5)
    Chem.RemoveStereochemistry(host)
    cc.predict(host, "13C", opener=server)
    sent = urllib.parse.parse_qs(server.requests[0].data.decode())["smiles"][0]
    assert sent in ("C/C=C/C", "C\\C=C\\C")


def test_predict_reports_progress():
    messages = []
    archive = make_archive(_embedded("C"), {0: -2.0})
    cc.predict(Chem.MolFromSmiles("C"), "13C", opener=FakeServer(archive=archive), progress=messages.append)
    assert messages[0].startswith("Submitting") and messages[-1].startswith("Downloading")


@pytest.mark.parametrize(
    "smiles, nucleus, message",
    [
        ("CCO.Cl", "13C", "more than one fragment"),
        ("O", "13C", "no carbon"),
        ("ClC(Cl)(Cl)Cl", "1H", "no hydrogen"),
    ],
)
def test_predict_refuses_before_sending(smiles, nucleus, message):
    server = FakeServer()
    with pytest.raises(cc.CascadeError, match=message):
        cc.predict(Chem.MolFromSmiles(smiles), nucleus, opener=server)
    assert server.requests == []  # nothing left the machine


def test_predict_needs_a_molecule():
    with pytest.raises(cc.CascadeError, match="draw or load"):
        cc.predict(None, "1H", opener=FakeServer())


def test_unsanitizable_structure_is_reported():
    mol = Chem.RWMol(Chem.MolFromSmiles("C", sanitize=False))
    mol.GetAtomWithIdx(0).SetNumExplicitHs(5)
    with pytest.raises(cc.CascadeError, match="sanitized"):
        cc.prepare_molecule(mol)
