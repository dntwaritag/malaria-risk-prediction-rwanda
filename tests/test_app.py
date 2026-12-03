import io

from tests.conftest import HH


def records(df, n=40):
    return df[["cluster"] + HH].head(n).to_dict("records")


def test_health(client):
    r = client.get("/health"); assert r.status_code == 200 and r.json() == {"status": "ok", "model_loaded": True}


def test_home_page_and_security_headers(client):
    r = client.get("/"); assert r.status_code == 200 and "Rwanda" in r.text
    assert r.headers["x-content-type-options"] == "nosniff" and "default-src 'self'" in r.headers["content-security-policy"]
    assert "img-src 'self' data: blob:" in r.headers["content-security-policy"]  # admin figures load as blob URLs


def test_model_card_and_clusters(client):
    assert client.get("/api/model").json()["evaluation"]["pr_auc_mean"] == 0.08
    assert len(client.get("/api/clusters").json()["clusters"]) == 2
    assert [c["cluster"] for c in client.get("/api/clusters?tier=highest").json()["clusters"]] == [1]


def test_score_json(client, artefacts):
    _, df = artefacts
    j = client.post("/api/score", json={"records": records(df)}).json()
    assert j["n"] == 40 and j["scores_are_relative"] and all(0 <= r["risk_score"] <= 1 for r in j["results"])
    ranks = [c["rank"] for c in j["clusters"]]; assert ranks == sorted(ranks)


def test_missing_and_extra_fields(client):
    j = client.post("/api/score", json={"records": [{"hv105": 30, "bogus": 1}, {"hv105": 5}]}).json()
    assert j["n"] == 2 and "bogus" in j["ignored_fields"] and "hv271" in j["missing_features"]


def test_score_csv_and_bad_input(client, artefacts):
    _, df = artefacts
    buf = df[["cluster"] + HH].head(30).to_csv(index=False).encode()
    assert client.post("/api/score/csv", files={"file": ("a.csv", io.BytesIO(buf), "text/csv")}).json()["n"] == 30
    assert client.post("/api/score/csv", files={"file": ("a.csv", io.BytesIO(b"\x00\xff"), "text/csv")}).status_code in (422, 200)
    assert client.post("/api/score", json={"records": []}).status_code == 422
    assert client.post("/api/score", json={}).status_code == 422


def test_template(client):
    assert client.get("/api/template.csv").text.startswith("cluster,hv105")


def test_docs_not_blocked_by_csp(client):
    r = client.get("/docs"); assert r.status_code == 200 and "content-security-policy" not in r.headers


def test_research_is_admin_only(client, monkeypatch):
    from app import main
    main.state.research = {"survey": {"n": 1}}
    monkeypatch.delenv("ADMIN_TOKEN", raising=False)
    assert client.get("/api/research").status_code == 404  # off when no token is configured
    assert client.get("/api/admin/check").status_code == 404
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    assert client.get("/api/research").status_code == 401
    assert client.get("/api/research", headers={"X-Admin-Token": "wrong"}).status_code == 401
    ok = client.get("/api/research", headers={"X-Admin-Token": "s3cret"})
    assert ok.status_code == 200 and ok.json()["survey"]["n"] == 1
    assert client.get("/api/admin/check", headers={"X-Admin-Token": "s3cret"}).json() == {"ok": True}
    main.state.research = {}
    assert client.get("/api/research", headers={"X-Admin-Token": "s3cret"}).status_code == 503


def test_admin_figures_need_token_and_reject_bad_names(client, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "s3cret")
    h = {"X-Admin-Token": "s3cret"}
    assert client.get("/api/admin/figures/fig6_3_subgroup_recall.png").status_code == 401
    r = client.get("/api/admin/figures/fig6_3_subgroup_recall.png", headers=h)
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert client.get("/api/admin/figures/..%2Fmain.py", headers=h).status_code == 404
    assert client.get("/api/admin/figures/missing.png", headers=h).status_code == 404
    assert client.get("/static/figures/fig6_3_subgroup_recall.png").status_code == 404  # no longer public


def test_public_summary_has_no_research_detail(client):
    from app import main
    main.state.research = {"summary": {"survey": {"n": 5}, "evaluation": {"pr_auc_mean": 0.06}}, "coefficients": [1]}
    j = client.get("/api/summary").json()
    assert j["survey"]["n"] == 5 and "coefficients" not in j
    main.state.research = {}
    assert client.get("/api/summary").status_code == 503


def test_built_frontend_assets_are_served(client):
    import re
    html = client.get("/").text
    assets = re.findall(r'(?:src|href)="(/static/[^"]+)"', html)
    assert any(a.endswith(".js") for a in assets), "index.html must reference the compiled bundle (run npm run build in frontend/)"
    for a in assets:
        assert client.get(a).status_code == 200, a
    assert "unsafe-inline" not in client.get("/").headers["content-security-policy"]


def test_missing_values_trigger_quality_warning(client):
    j = client.post("/api/score", json={"records": [{"hv105": 30}]}).json()
    assert j["missing_share"] > 0.5 and j["quality_warning"]


def test_percentile_from_reference(client, artefacts, monkeypatch):
    import numpy as np
    from app.main import state
    _, df = artefacts
    monkeypatch.setattr(state, "reference", list(np.linspace(0, 1, 101)))
    res = client.post("/api/score", json={"records": records(df, 5)}).json()["results"]
    assert all(0 <= r["percentile"] <= 100 for r in res)
    monkeypatch.setattr(state, "reference", [])
    assert client.post("/api/score", json={"records": records(df, 5)}).json()["results"][0]["percentile"] is None
