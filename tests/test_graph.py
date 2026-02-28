"""Tests for knowledge graph read endpoints."""


class TestGraphStats:
    def test_stats_returns_200(self, client):
        resp = client.get("/api/v1/graph/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["node_count"] == 3
        assert data["edge_count"] == 2
        assert "entity_types" in data

    def test_stats_entity_types(self, client):
        data = client.get("/api/v1/graph/stats").json()
        assert data["entity_types"]["ORGANIZATION"] == 1
        assert data["entity_types"]["PERSON"] == 1
        assert data["entity_types"]["LOCATION"] == 1


class TestGraphData:
    def test_graph_data_returns_nodes_and_edges(self, client):
        resp = client.get("/api/v1/graph")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["nodes"]) == 3
        assert len(data["edges"]) == 2
        assert "stats" in data

    def test_graph_data_max_nodes(self, client):
        resp = client.get("/api/v1/graph?max_nodes=1")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["nodes"]) == 1

    def test_graph_node_structure(self, client):
        data = client.get("/api/v1/graph").json()
        node = next(n for n in data["nodes"] if n["id"] == "ACME CORP")
        assert node["entity_type"] == "ORGANIZATION"
        assert node["description"] == "A tech company"

    def test_graph_edge_structure(self, client):
        data = client.get("/api/v1/graph").json()
        edge = next(e for e in data["edges"] if e["source"] == "ACME CORP")
        assert edge["target"] == "JOHN DOE"
        assert edge["keywords"] == "CEO, founder"
        assert edge["weight"] == 1.0


class TestGraphLabels:
    def test_labels_returns_list(self, client):
        resp = client.get("/api/v1/graph/labels")
        assert resp.status_code == 200
        data = resp.json()
        assert "labels" in data
        labels = data["labels"]
        assert "ORGANIZATION" in labels
        assert "PERSON" in labels
        assert "LOCATION" in labels

    def test_popular_labels_sorted(self, client):
        resp = client.get("/api/v1/graph/labels/popular")
        assert resp.status_code == 200
        data = resp.json()
        assert "labels" in data
        assert len(data["labels"]) == 3
        # Each should have label and count
        assert "label" in data["labels"][0]
        assert "count" in data["labels"][0]

    def test_popular_labels_limit(self, client):
        resp = client.get("/api/v1/graph/labels/popular?limit=1")
        assert resp.status_code == 200
        assert len(resp.json()["labels"]) == 1


class TestSubgraph:
    def test_subgraph_returns_data(self, client):
        resp = client.get("/api/v1/graph/subgraph?label=ACME CORP")
        assert resp.status_code == 200
        data = resp.json()
        assert "nodes" in data
        assert "edges" in data
        assert len(data["nodes"]) > 0

    def test_subgraph_nonexistent_entity(self, client):
        resp = client.get("/api/v1/graph/subgraph?label=DOES NOT EXIST")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["nodes"]) == 0

    def test_subgraph_requires_label(self, client):
        resp = client.get("/api/v1/graph/subgraph")
        assert resp.status_code == 422


class TestEntityDetail:
    def test_entity_detail_returns_data(self, client):
        resp = client.get("/api/v1/graph/entities/JOHN DOE")
        assert resp.status_code == 200
        data = resp.json()
        assert data["entity"]["id"] == "JOHN DOE"
        assert data["entity"]["entity_type"] == "PERSON"
        assert len(data["neighbors"]) > 0
        assert len(data["edges"]) > 0

    def test_entity_detail_nonexistent(self, client):
        resp = client.get("/api/v1/graph/entities/NOBODY")
        assert resp.status_code == 200
        data = resp.json()
        assert "error" in data

    def test_entity_neighbors_included(self, client):
        data = client.get("/api/v1/graph/entities/JOHN DOE").json()
        neighbor_ids = [n["id"] for n in data["neighbors"]]
        assert "ACME CORP" in neighbor_ids or "NEW YORK" in neighbor_ids


class TestEntityExists:
    def test_entity_exists_true(self, client):
        resp = client.get("/api/v1/graph/entities/ACME CORP/exists")
        assert resp.status_code == 200
        data = resp.json()
        assert data["entity_name"] == "ACME CORP"
        assert data["exists"] is True

    def test_entity_exists_false(self, client):
        resp = client.get("/api/v1/graph/entities/UNKNOWN ENTITY/exists")
        assert resp.status_code == 200
        data = resp.json()
        assert data["exists"] is False
