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
