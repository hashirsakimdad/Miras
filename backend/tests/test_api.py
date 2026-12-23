import json

from fastapi.testclient import TestClient

from backend.app.schemas.document import ILLEGIBLE
from backend.app.services.storage_service import LocalStorage, verify_chain
from backend.tests.conftest import make_page, png


def upload_and_restore(client: TestClient) -> dict:
    res = client.post("/api/documents/upload", files={"file": ("page.png", png(make_page()), "image/png")})
    assert res.status_code == 200, res.text
    doc_id = res.json()["id"]
    res = client.post(f"/api/documents/{doc_id}/restore")
    assert res.status_code == 200, res.text
    return res.json()


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body == {
        "status": "ok",
        "model_loaded": False,
        "ocr_engine": "fake",
        "llm_enabled": False,
        "storage": "local",
    }


def test_upload_rejects_bad_files(client: TestClient) -> None:
    assert client.post("/api/documents/upload", files={"file": ("a.txt", b"hi", "text/plain")}).status_code == 415
    assert client.post("/api/documents/upload", files={"file": ("a.png", b"nope", "image/png")}).status_code == 415
    assert client.get("/api/documents/doesnotexist").status_code == 404
    assert client.get("/api/documents/../../etc").status_code == 404


def test_full_clerk_workflow(client: TestClient) -> None:
    doc = upload_and_restore(client)
    doc_id = doc["id"]
    assert doc["status"] == "restored" and doc["mask_ratio"] > 0 and not doc["model_used"]
    rows = doc["record"]["rows"]
    assert rows[1]["owner_details"] == ILLEGIBLE

    for kind in ("raw", "mask", "restored", "overlay"):
        res = client.get(f"/api/documents/{doc_id}/images/{kind}")
        assert res.status_code == 200 and res.headers["content-type"] == "image/png"
    assert client.get(f"/api/documents/{doc_id}/images/secret").status_code == 404

    # Audit before manual entry -> incomplete, sign-off blocked.
    doc = client.post(f"/api/documents/{doc_id}/audit").json()
    assert doc["audit"]["status"] == "incomplete"
    res = client.post(f"/api/documents/{doc_id}/signoff", json={"clerk_name": "Clerk A"})
    assert res.status_code == 409 and ILLEGIBLE in res.json()["detail"]

    # Clerk types the name, tries to wipe the server flags, enters the Khasra total.
    rows[1]["owner_details"] = "بشیر ولد علی"
    rows[1]["reconstructed_flags"] = []
    rows[1]["illegible_fields"] = []
    res = client.put(
        f"/api/documents/{doc_id}/rows",
        json={"rows": rows, "khasra_total": {"kanal": 9, "marla": 0, "sarsahi": 0}, "editor": "Clerk A"},
    )
    assert res.status_code == 200
    doc = res.json()
    assert doc["record"]["rows"][1]["illegible_fields"] == ["owner_details"]  # server kept its flags
    assert doc["status"] == "restored" and doc["audit"] is None

    doc = client.post(f"/api/documents/{doc_id}/audit").json()
    assert doc["audit"]["status"] == "pass", doc["audit"]
    res = client.post(f"/api/documents/{doc_id}/signoff", json={"clerk_name": "Clerk A"})
    assert res.status_code == 409 and "verify owner_details" in res.json()["detail"]

    rows = doc["record"]["rows"]
    rows[1]["verified_fields"] = ["owner_details"]
    client.put(
        f"/api/documents/{doc_id}/rows",
        json={"rows": rows, "khasra_total": {"kanal": 9, "marla": 0, "sarsahi": 0}, "editor": "Clerk A"},
    )
    client.post(f"/api/documents/{doc_id}/audit")
    res = client.post(f"/api/documents/{doc_id}/signoff", json={"clerk_name": "Clerk A"})
    assert res.status_code == 200, res.text
    doc = res.json()
    assert doc["status"] == "signed_off" and len(doc["signoff"]["sha256"]) == 64

    # Signed documents are frozen.
    assert client.put(f"/api/documents/{doc_id}/rows", json={"rows": rows, "editor": "x"}).status_code == 409
    assert client.post(f"/api/documents/{doc_id}/restore").status_code == 409

    res = client.get(f"/api/documents/{doc_id}/export?format=json")
    assert res.status_code == 200
    exported = json.loads(res.content)
    assert exported["sha256"] == res.headers["x-content-sha256"]
    assert exported["payload"]["document"]["signoff"]["clerk_name"] == "Clerk A"

    res = client.get(f"/api/documents/{doc_id}/export?format=pdf")
    assert res.status_code == 200 and res.content.startswith(b"%PDF")

    log = client.get(f"/api/documents/{doc_id}/audit-log").json()
    assert [e["action"] for e in log] == [
        "upload",
        "restore",
        "audit",
        "edit_rows",
        "audit",
        "edit_rows",
        "audit",
        "signoff",
    ]
    assert log[3]["actor"] == "Clerk A" and log[3]["details"]["changed"] == {"r002": ["owner_details"]}


def test_audit_log_tamper_detected(client: TestClient) -> None:
    doc = upload_and_restore(client)
    storage: LocalStorage = client.app.state.storage
    entries = storage.get_audit_log(doc["id"])
    assert verify_chain(entries)
    entries[1].details["rows"] = 99
    assert not verify_chain(entries)


def test_list_documents_newest_first(client: TestClient) -> None:
    a = upload_and_restore(client)["id"]
    b = upload_and_restore(client)["id"]
    assert [d["id"] for d in client.get("/api/documents").json()][:2] == [b, a]


def test_khasra_lines_keep_server_flags_and_block_signoff(client: TestClient) -> None:
    from backend.app.schemas.document import KhasraLine, LandArea

    doc = upload_and_restore(client)
    doc_id = doc["id"]
    storage = client.app.state.storage
    stored = storage.get_document(doc_id)
    stored.record.khasra_lines = [
        KhasraLine(line_id="k000", khewat_no="7", khasra_no="12", area=LandArea(kanal=4, marla=10)),
        KhasraLine(
            line_id="k001", khewat_no="7", khasra_no="13", area=LandArea(kanal=4), low_confidence_fields=["area"]
        ),
        KhasraLine(line_id="k002", khewat_no="7", area=LandArea(kanal=9, marla=10), is_total=True),
    ]
    storage.save_document(stored)

    # A save without khasra_lines (a client that does not show them) keeps them.
    rows = doc["record"]["rows"]
    rows[1]["owner_details"] = "بشیر ولد علی"
    rows[1]["verified_fields"] = ["owner_details"]
    # the entered total is checked against the khasra lines (4-10 + 5-0 once corrected), not the owner rows
    body = {"rows": rows, "khasra_total": {"kanal": 9, "marla": 10, "sarsahi": 0}, "editor": "Clerk A"}
    doc = client.put(f"/api/documents/{doc_id}/rows", json=body).json()
    assert [ln["line_id"] for ln in doc["record"]["khasra_lines"]] == ["k000", "k001", "k002"]

    doc = client.post(f"/api/documents/{doc_id}/audit").json()
    sums = [c for c in doc["audit"]["checks"] if c["name"] == "khasra_sum"]
    assert sums[0]["status"] == "fail" and "short by 1K-0M-0S" in sums[0]["message"]

    # The clerk corrects the area and tries to clear the server's flag: the flag stays, verification counts.
    lines = doc["record"]["khasra_lines"]
    lines[1]["area"] = {"kanal": 5, "marla": 0, "sarsahi": 0}
    lines[1]["low_confidence_fields"] = []
    doc = client.put(f"/api/documents/{doc_id}/rows", json={**body, "khasra_lines": lines}).json()
    assert doc["record"]["khasra_lines"][1]["low_confidence_fields"] == ["area"]
    doc = client.post(f"/api/documents/{doc_id}/audit").json()
    assert doc["audit"]["status"] == "pass", doc["audit"]
    res = client.post(f"/api/documents/{doc_id}/signoff", json={"clerk_name": "Clerk A"})
    assert res.status_code == 409 and "Khasra line k001: verify area" in res.json()["detail"]

    lines = doc["record"]["khasra_lines"]
    lines[1]["verified_fields"] = ["area", "not_a_field"]
    doc = client.put(f"/api/documents/{doc_id}/rows", json={**body, "khasra_lines": lines}).json()
    assert doc["record"]["khasra_lines"][1]["verified_fields"] == ["area"]
    client.post(f"/api/documents/{doc_id}/audit")
    assert client.post(f"/api/documents/{doc_id}/signoff", json={"clerk_name": "Clerk A"}).status_code == 200
    log = client.get(f"/api/documents/{doc_id}/audit-log").json()
    edits = [e["details"].get("changed_khasra_lines") for e in log if e["action"] == "edit_rows"]
    assert edits == [None, {"k001": ["area"]}, {}]  # the first save left the lines out


class _GatedLLM:
    """Fake LLM whose reply waits until the test opens the gate, so the test can act while it 'thinks'."""

    def __init__(self) -> None:
        import threading

        self.gate = threading.Event()

    def complete_json(self, system: str, user: str) -> dict:
        self.gate.wait(10)
        row = next(r for r in json.loads(user)["rows"] if r.get("owner_details"))  # quote a row that is on the page
        return {"findings": [{"row_id": row["row_id"], "quote": row["owner_details"], "note": "checked"}]}


def _wait_for(client: TestClient, doc_id: str, done, timeout: float = 10.0) -> dict:  # noqa: ANN001
    import time

    end = time.time() + timeout
    while True:
        doc = client.get(f"/api/documents/{doc_id}").json()
        if done(doc) or time.time() > end:
            return doc
        time.sleep(0.05)


def test_audit_returns_at_once_and_llm_notes_follow(client: TestClient) -> None:
    from backend.app.routers.documents import LLM_PENDING_NOTE

    llm = _GatedLLM()
    client.app.state.llm = llm
    doc_id = upload_and_restore(client)["id"]
    doc = client.post(f"/api/documents/{doc_id}/audit").json()  # returns while the LLM is still blocked
    assert doc["status"] == "audited" and doc["audit"]["llm_notes"] == LLM_PENDING_NOTE
    assert not doc["audit"]["llm_used"]
    checks = doc["audit"]["checks"]
    llm.gate.set()
    doc = _wait_for(client, doc_id, lambda d: d["audit"]["llm_used"])
    assert doc["audit"]["llm_used"] and "checked" in doc["audit"]["llm_notes"]
    assert doc["audit"]["checks"] == checks and doc["status"] == "audited"  # the LLM changes no check
    actions = [e["action"] for e in client.get(f"/api/documents/{doc_id}/audit-log").json()]
    assert actions[-1] == "llm_review"


def test_llm_review_of_an_edited_page_is_dropped(client: TestClient) -> None:
    llm = _GatedLLM()
    client.app.state.llm = llm
    doc = upload_and_restore(client)
    doc_id, rows = doc["id"], doc["record"]["rows"]
    client.post(f"/api/documents/{doc_id}/audit")
    res = client.put(f"/api/documents/{doc_id}/rows", json={"rows": rows, "khasra_total": None, "editor": "A"})
    assert res.status_code == 200 and res.json()["audit"] is None
    llm.gate.set()
    import time

    time.sleep(0.5)  # let the background review finish
    doc = client.get(f"/api/documents/{doc_id}").json()
    assert doc["status"] == "restored" and doc["audit"] is None
    actions = [e["action"] for e in client.get(f"/api/documents/{doc_id}/audit-log").json()]
    assert "llm_review" not in actions
