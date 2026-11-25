import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_run_and_list_evaluations_api(client: AsyncClient, test_user_and_token):
    headers = test_user_and_token["headers"]

    # Trigger Proposed system evaluation
    run_res = await client.post(
        "/api/v1/evaluations/run",
        headers=headers,
        json={"baseline_name": "proposed", "dataset_name": "mixed_multimodal_eval", "sample_size": 6},
    )
    assert run_res.status_code == 201
    run_data = run_res.json()
    assert run_data["status"] == "completed"
    assert run_data["baseline_name"] == "proposed"
    assert run_data["metrics"]["abstention_recall"] == 1.0

    # List evaluations
    list_res = await client.get("/api/v1/evaluations", headers=headers)
    assert list_res.status_code == 200
    assert any(r["id"] == run_data["id"] for r in list_res.json())

    # Get single evaluation
    get_res = await client.get(f"/api/v1/evaluations/{run_data['id']}", headers=headers)
    assert get_res.status_code == 200
    assert get_res.json()["id"] == run_data["id"]

