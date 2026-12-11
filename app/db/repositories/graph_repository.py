from __future__ import annotations

import hashlib
import json
from typing import Any

from app.db.falkordb_client import client


class GraphRepository:
    def __init__(self, graph: Any | None = None) -> None:
        self._graph = graph

    @property
    def graph(self) -> Any:
        if self._graph is None:
            self._graph = client.graph()
        return self._graph

    def replace_document_graph(
        self,
        document: dict[str, Any],
        parents: list[dict[str, Any]],
        children: list[dict[str, Any]],
        entities: list[dict[str, Any]],
        relations: list[dict[str, Any]],
    ) -> None:
        document_id = str(document["document_id"])
        self.graph.query(
            "MATCH (n) WHERE n.document_id = $document_id DETACH DELETE n",
            params={"document_id": document_id},
        )
        self.graph.query(
            """
            MERGE (d:Document {id: $document_id})
            SET d.document_id = $document_id, d.title = $title,
                d.source_path = $source_path, d.mime_type = $mime_type,
                d.tenant_id = $tenant_id
            """,
            params={
                "document_id": document_id,
                "title": str(document.get("title") or ""),
                "source_path": str(document.get("source_path") or ""),
                "mime_type": str(document.get("mime_type") or ""),
                "tenant_id": str((document.get("metadata") or {}).get("tenant_id") or "default"),
            },
        )

        for parent in parents:
            self.graph.query(
                """
                MATCH (d:Document {id: $document_id})
                MERGE (p:ParentChunk {id: $parent_id})
                SET p.document_id = $document_id, p.parent_index = $parent_index,
                    p.metadata_json = $metadata_json, p.tenant_id = $tenant_id
                MERGE (d)-[:HAS_PARENT]->(p)
                """,
                params={
                    "document_id": document_id,
                    "parent_id": parent["parent_id"],
                    "parent_index": parent["parent_index"],
                    "metadata_json": json.dumps(parent.get("metadata") or {}, ensure_ascii=False),
                    "tenant_id": str((document.get("metadata") or {}).get("tenant_id") or "default"),
                },
            )

        for child in children:
            self.graph.query(
                """
                MATCH (p:ParentChunk {id: $parent_id})
                MERGE (c:ChildChunk {id: $child_id})
                SET c.document_id = $document_id, c.child_index = $child_index,
                    c.metadata_json = $metadata_json, c.tenant_id = $tenant_id
                MERGE (p)-[:HAS_CHILD]->(c)
                """,
                params={
                    "document_id": document_id,
                    "parent_id": child["parent_id"],
                    "child_id": child["child_id"],
                    "child_index": child["chunk_index"],
                    "metadata_json": json.dumps(child.get("metadata") or {}, ensure_ascii=False),
                    "tenant_id": str((document.get("metadata") or {}).get("tenant_id") or "default"),
                },
            )

        entity_ids: dict[str, str] = {}
        for entity in entities:
            name = " ".join(str(entity.get("name") or "").split())
            entity_id = self._entity_id(document_id, name)
            entity_ids[name.casefold()] = entity_id
            self.graph.query(
                """
                MATCH (d:Document {id: $document_id})
                MERGE (e:Entity {id: $entity_id})
                SET e.document_id = $document_id, e.name = $name,
                    e.type = $entity_type, e.label = $label,
                    e.tenant_id = $tenant_id
                MERGE (d)-[:HAS_ENTITY]->(e)
                """,
                params={
                    "document_id": document_id,
                    "entity_id": entity_id,
                    "name": name,
                    "entity_type": str(entity.get("type") or ""),
                    "label": str(entity.get("label") or ""),
                    "tenant_id": str((document.get("metadata") or {}).get("tenant_id") or "default"),
                },
            )

        for index, relation in enumerate(relations):
            source = " ".join(str(relation.get("source") or "").split())
            target = " ".join(str(relation.get("target") or "").split())
            source_id = entity_ids.get(source.casefold()) or self._entity_id(document_id, source)
            target_id = entity_ids.get(target.casefold()) or self._entity_id(document_id, target)
            relation_id = f"{document_id}:relation:{index}"
            for entity_id, name in ((source_id, source), (target_id, target)):
                self.graph.query(
                    """
                    MATCH (d:Document {id: $document_id})
                    MERGE (e:Entity {id: $entity_id})
                    SET e.document_id = $document_id, e.name = $name,
                        e.tenant_id = $tenant_id
                    MERGE (d)-[:HAS_ENTITY]->(e)
                    """,
                    params={
                        "document_id": document_id,
                        "entity_id": entity_id,
                        "name": name,
                        "tenant_id": str((document.get("metadata") or {}).get("tenant_id") or "default"),
                    },
                )
            self.graph.query(
                """
                MATCH (d:Document {id: $document_id})
                MATCH (source:Entity {id: $source_id})
                MATCH (target:Entity {id: $target_id})
                MERGE (r:Relation {id: $relation_id})
                SET r.document_id = $document_id, r.source = $source,
                    r.relation = $relation, r.target = $target,
                    r.tenant_id = $tenant_id
                MERGE (d)-[:HAS_RELATION]->(r)
                MERGE (source)-[edge:RELATED_TO {id: $relation_id}]->(target)
                SET edge.relation = $relation, edge.document_id = $document_id
                """,
                params={
                    "document_id": document_id,
                    "source_id": source_id,
                    "target_id": target_id,
                    "relation_id": relation_id,
                    "source": source,
                    "relation": str(relation.get("relation") or "related_to"),
                    "target": target,
                    "tenant_id": str((document.get("metadata") or {}).get("tenant_id") or "default"),
                },
            )

    def delete_document_graph(self, document_id: str) -> None:
        self.graph.query(
            "MATCH (n) WHERE n.document_id = $document_id DETACH DELETE n",
            params={"document_id": document_id},
        )

    def get_document_graph_counts(self, document_id: str) -> dict[str, int]:
        result = self.graph.ro_query(
            """
            MATCH (d:Document {id: $document_id})
            OPTIONAL MATCH (d)-[:HAS_PARENT]->(p:ParentChunk)
            OPTIONAL MATCH (p)-[:HAS_CHILD]->(c:ChildChunk)
            WITH d, count(DISTINCT p) AS parent_count, count(DISTINCT c) AS child_count
            OPTIONAL MATCH (d)-[:HAS_ENTITY]->(e:Entity)
            WITH d, parent_count, child_count, count(DISTINCT e) AS entity_count
            OPTIONAL MATCH (d)-[:HAS_RELATION]->(r:Relation)
            RETURN count(DISTINCT d), parent_count, child_count, entity_count,
                   count(DISTINCT r)
            """,
            params={"document_id": document_id},
        )
        rows = result.result_set
        if not rows:
            return {
                "document_count": 0,
                "parent_count": 0,
                "child_count": 0,
                "entity_count": 0,
                "relation_count": 0,
            }
        row = rows[0]
        return {
            "document_count": int(row[0]),
            "parent_count": int(row[1]),
            "child_count": int(row[2]),
            "entity_count": int(row[3]),
            "relation_count": int(row[4]),
        }

    def compare_document_graph_identity(
        self,
        document: dict[str, Any],
        parents: list[dict[str, Any]],
        children: list[dict[str, Any]],
        entities: list[dict[str, Any]],
        relations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        document_id = str(document["document_id"])
        tenant_id = str((document.get("metadata") or {}).get("tenant_id") or "default")
        expected_nodes: dict[str, dict[str, dict[str, Any]]] = {
            "documents": {
                document_id: {
                    "document_id": document_id,
                    "title": str(document.get("title") or ""),
                    "source_path": str(document.get("source_path") or ""),
                    "mime_type": str(document.get("mime_type") or ""),
                    "tenant_id": tenant_id,
                }
            },
            "parents": {},
            "children": {},
            "entities": {},
            "relations": {},
        }
        for parent in parents:
            parent_id = str(parent["parent_id"])
            expected_nodes["parents"][parent_id] = {
                "document_id": document_id,
                "parent_index": int(parent["parent_index"]),
                "metadata_json": json.dumps(
                    parent.get("metadata") or {},
                    ensure_ascii=False,
                ),
                "tenant_id": tenant_id,
            }
        for child in children:
            child_id = str(child["child_id"])
            expected_nodes["children"][child_id] = {
                "document_id": document_id,
                "child_index": int(child["chunk_index"]),
                "metadata_json": json.dumps(
                    child.get("metadata") or {},
                    ensure_ascii=False,
                ),
                "tenant_id": tenant_id,
            }

        entity_ids: dict[str, str] = {}
        for entity in entities:
            name = " ".join(str(entity.get("name") or "").split())
            entity_id = self._entity_id(document_id, name)
            entity_ids[name.casefold()] = entity_id
            expected_nodes["entities"][entity_id] = {
                "document_id": document_id,
                "name": name,
                "type": str(entity.get("type") or ""),
                "label": str(entity.get("label") or ""),
                "tenant_id": tenant_id,
            }

        expected_links: dict[str, set[tuple[str, ...]]] = {
            "has_parent": set(),
            "has_child": set(),
            "has_entity": set(),
            "has_relation": set(),
            "related_to": set(),
        }
        for parent in parents:
            expected_links["has_parent"].add((str(parent["parent_id"]),))
        for child in children:
            expected_links["has_child"].add(
                (str(child["parent_id"]), str(child["child_id"]))
            )
        for entity_id in expected_nodes["entities"]:
            expected_links["has_entity"].add((entity_id,))
        for index, relation in enumerate(relations):
            source = " ".join(str(relation.get("source") or "").split())
            target = " ".join(str(relation.get("target") or "").split())
            source_id = entity_ids.get(source.casefold()) or self._entity_id(
                document_id,
                source,
            )
            target_id = entity_ids.get(target.casefold()) or self._entity_id(
                document_id,
                target,
            )
            relation_id = f"{document_id}:relation:{index}"
            expected_nodes["entities"].setdefault(
                source_id,
                {
                    "document_id": document_id,
                    "name": source,
                    "tenant_id": tenant_id,
                },
            )
            expected_nodes["entities"][source_id]["name"] = source
            expected_nodes["entities"].setdefault(
                target_id,
                {
                    "document_id": document_id,
                    "name": target,
                    "tenant_id": tenant_id,
                },
            )
            expected_nodes["entities"][target_id]["name"] = target
            expected_nodes["relations"][relation_id] = {
                "document_id": document_id,
                "source": source,
                "relation": str(relation.get("relation") or "related_to"),
                "target": target,
                "tenant_id": tenant_id,
            }
            expected_links["has_entity"].update({(source_id,), (target_id,)})
            expected_links["has_relation"].add((relation_id,))
            expected_links["related_to"].add(
                (
                    relation_id,
                    source_id,
                    target_id,
                    str(relation.get("relation") or "related_to"),
                )
            )

        actual_nodes = {
            "documents": self._read_node_map(
                "MATCH (n:Document {id: $document_id})",
                document_id,
                "id",
            ),
            "parents": self._read_node_map(
                "MATCH (n:ParentChunk {document_id: $document_id})",
                document_id,
                "id",
            ),
            "children": self._read_node_map(
                "MATCH (n:ChildChunk {document_id: $document_id})",
                document_id,
                "id",
            ),
            "entities": self._read_node_map(
                "MATCH (n:Entity {document_id: $document_id})",
                document_id,
                "id",
            ),
            "relations": self._read_node_map(
                "MATCH (n:Relation {document_id: $document_id})",
                document_id,
                "id",
            ),
        }
        actual_links = {
            "has_parent": self._read_link_set(
                "MATCH (d:Document {id: $document_id})-[:HAS_PARENT]->(p:ParentChunk) "
                "RETURN p.id",
                document_id,
                1,
            ),
            "has_child": self._read_link_set(
                "MATCH (p:ParentChunk)-[:HAS_CHILD]->(c:ChildChunk) "
                "WHERE p.document_id = $document_id RETURN p.id, c.id",
                document_id,
                2,
            ),
            "has_entity": self._read_link_set(
                "MATCH (d:Document {id: $document_id})-[:HAS_ENTITY]->(e:Entity) "
                "RETURN e.id",
                document_id,
                1,
            ),
            "has_relation": self._read_link_set(
                "MATCH (d:Document {id: $document_id})-[:HAS_RELATION]->(r:Relation) "
                "RETURN r.id",
                document_id,
                1,
            ),
            "related_to": self._read_link_set(
                "MATCH (s:Entity)-[r:RELATED_TO]->(t:Entity) "
                "WHERE r.document_id = $document_id "
                "RETURN r.id, s.id, t.id, r.relation",
                document_id,
                4,
            ),
        }

        node_differences = {
            name: self._compare_node_maps(expected, actual_nodes[name])
            for name, expected in expected_nodes.items()
        }
        link_differences = {
            name: {
                "missing": sorted(expected - actual_links[name]),
                "extra": sorted(actual_links[name] - expected),
            }
            for name, expected in expected_links.items()
        }
        return {
            "document_id": document_id,
            "consistent": not any(
                difference["missing_ids"]
                or difference["extra_ids"]
                or difference["mismatched"]
                for difference in node_differences.values()
            )
            and not any(
                difference["missing"] or difference["extra"]
                for difference in link_differences.values()
            ),
            "nodes": node_differences,
            "relationships": link_differences,
        }

    def _read_node_map(
        self,
        match_clause: str,
        document_id: str,
        id_field: str,
    ) -> dict[str, dict[str, Any]]:
        return {
            str(properties[id_field]): properties
            for properties in self._read_nodes(
                match_clause + " RETURN properties(n) AS properties",
                {"document_id": document_id},
            )
            if properties.get(id_field) is not None
        }

    def _read_link_set(
        self,
        query: str,
        document_id: str,
        field_count: int,
    ) -> set[tuple[str, ...]]:
        result = self.graph.ro_query(query, params={"document_id": document_id})
        return {
            tuple(str(value) for value in row)
            for row in result.result_set
            if row and len(row) == field_count and all(value is not None for value in row)
        }

    @staticmethod
    def _compare_node_maps(
        expected: dict[str, dict[str, Any]],
        actual: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        expected_ids = set(expected)
        actual_ids = set(actual)
        mismatched = []
        for node_id in sorted(expected_ids & actual_ids):
            fields = sorted(
                field
                for field, value in expected[node_id].items()
                if actual[node_id].get(field) != value
            )
            if fields:
                mismatched.append({"id": node_id, "fields": fields})
        return {
            "missing_ids": sorted(expected_ids - actual_ids),
            "extra_ids": sorted(actual_ids - expected_ids),
            "mismatched": mismatched,
        }

    def list_entities(
        self,
        tenant_id: str,
        active_document_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if active_document_ids is not None and not active_document_ids:
            return []
        query = "MATCH (e:Entity) WHERE e.tenant_id = $tenant_id"
        params: dict[str, Any] = {"tenant_id": tenant_id}
        if active_document_ids is not None:
            query += " AND e.document_id IN $active_document_ids"
            params["active_document_ids"] = sorted(active_document_ids)
        return self._read_nodes(query + " RETURN properties(e) AS properties", params)

    def list_relations(
        self,
        tenant_id: str,
        active_document_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        if active_document_ids is not None and not active_document_ids:
            return []
        query = "MATCH (r:Relation) WHERE r.tenant_id = $tenant_id"
        params: dict[str, Any] = {"tenant_id": tenant_id}
        if active_document_ids is not None:
            query += " AND r.document_id IN $active_document_ids"
            params["active_document_ids"] = sorted(active_document_ids)
        return self._read_nodes(query + " RETURN properties(r) AS properties", params)

    def update_document_tenant(
        self,
        document_ids: list[str],
        source_tenant: str,
        target_tenant: str,
    ) -> None:
        if not document_ids:
            return
        self.graph.query(
            """
            MATCH (n)
            WHERE n.document_id IN $document_ids
              AND n.tenant_id = $source_tenant
            SET n.tenant_id = $target_tenant
            """,
            params={
                "document_ids": document_ids,
                "source_tenant": source_tenant,
                "target_tenant": target_tenant,
            },
        )

    def _read_nodes(
        self,
        query: str,
        params: dict[str, Any],
    ) -> list[dict[str, Any]]:
        result = self.graph.ro_query(query, params=params)
        return [
            dict(row[0])
            for row in result.result_set
            if row and isinstance(row[0], dict)
        ]

    @staticmethod
    def _entity_id(document_id: str, name: str) -> str:
        normalized = " ".join(name.casefold().split())
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:20]
        return f"{document_id}:entity:{digest}"
