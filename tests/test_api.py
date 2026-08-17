from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}

def test_health_details():
    response = client.get("/health/details")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "components" in data
    # components is a list of dicts, each with a 'name' key
    component_names = [c["name"] for c in data["components"]]
    assert "qdrant" in component_names
    assert "fastapi" in component_names

def test_list_documents_empty():
    response = client.get("/documents")
    assert response.status_code == 200
    data = response.json()
    assert "documents" in data
