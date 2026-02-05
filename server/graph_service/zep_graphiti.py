"""Graphiti server initialization for FalkorDB + Ollama.

Uses FalkorDriver directly (bugs 1-3 are fixed in graphiti_core):
  - Bug 1: build_indices_and_constraints() filters relationship indices
  - Bug 2: clone() preserves subclass type via type(self)
  - Bug 3: @handle_multiple_group_ids handles len(group_ids) >= 1

Configures LLM/embedder to use Ollama via OpenAI-compatible endpoints.
"""

import logging
from typing import Annotated

from fastapi import Depends, HTTPException
from graphiti_core import Graphiti  # type: ignore
from graphiti_core.driver.falkordb_driver import FalkorDriver  # type: ignore
from graphiti_core.edges import EntityEdge  # type: ignore
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig  # type: ignore
from graphiti_core.errors import EdgeNotFoundError, GroupsEdgesNotFoundError, NodeNotFoundError
from graphiti_core.llm_client.config import LLMConfig  # type: ignore
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient  # type: ignore
from graphiti_core.nodes import EntityNode, EpisodicNode  # type: ignore

from graph_service.config import ZepEnvDep
from graph_service.dto import FactResult

logger = logging.getLogger(__name__)


def _parse_redis_uri(uri: str) -> tuple[str, int, str | None]:
    """Parse redis://host:port or redis://:password@host:port into components."""
    rest = uri.replace('redis://', '')
    password = None
    if '@' in rest:
        creds, rest = rest.rsplit('@', 1)
        if creds.startswith(':'):
            password = creds[1:]
        else:
            password = creds
    host = 'localhost'
    port = 6379
    if ':' in rest:
        host, port_str = rest.rsplit(':', 1)
        port = int(port_str)
    elif rest:
        host = rest
    return host, port, password


def _create_driver(settings):
    """Create FalkorDB driver from settings."""
    host, port, password = _parse_redis_uri(settings.falkordb_uri)
    kwargs = {'host': host, 'port': port, 'database': settings.falkordb_database}
    if password:
        kwargs['password'] = password
    return FalkorDriver(**kwargs)


def _create_llm_client(settings):
    """Create LLM client configured for Ollama or OpenAI-compatible endpoint."""
    config = LLMConfig(
        api_key=settings.openai_api_key or 'ollama',
        base_url=settings.openai_base_url,
    )
    if settings.model_name:
        config.model = settings.model_name
    if settings.small_model_name:
        config.small_model = settings.small_model_name
    return OpenAIGenericClient(config=config)


def _create_embedder(settings):
    """Create embedder configured for Ollama or OpenAI-compatible endpoint."""
    base_url = settings.embedder_base_url or settings.openai_base_url
    api_key = settings.embedder_api_key or settings.openai_api_key or 'ollama'
    model = settings.embedding_model_name or 'nomic-embed-text'

    # nomic-embed-text = 768 dims, text-embedding-3-small = 1536
    dim = 768 if 'nomic' in model else 1536

    return OpenAIEmbedder(
        config=OpenAIEmbedderConfig(
            api_key=api_key,
            embedding_model=model,
            embedding_dim=dim,
            base_url=base_url,
        )
    )


class ZepGraphiti(Graphiti):
    def __init__(self, graph_driver, llm_client=None, embedder=None):
        super().__init__(graph_driver=graph_driver, llm_client=llm_client, embedder=embedder)

    async def save_entity_node(self, name: str, uuid: str, group_id: str, summary: str = ''):
        new_node = EntityNode(
            name=name,
            uuid=uuid,
            group_id=group_id,
            summary=summary,
        )
        await new_node.generate_name_embedding(self.embedder)
        await new_node.save(self.driver)
        return new_node

    async def get_entity_edge(self, uuid: str):
        try:
            edge = await EntityEdge.get_by_uuid(self.driver, uuid)
            return edge
        except EdgeNotFoundError as e:
            raise HTTPException(status_code=404, detail=e.message) from e

    async def delete_group(self, group_id: str):
        try:
            edges = await EntityEdge.get_by_group_ids(self.driver, [group_id])
        except GroupsEdgesNotFoundError:
            logger.warning(f'No edges found for group {group_id}')
            edges = []

        nodes = await EntityNode.get_by_group_ids(self.driver, [group_id])
        episodes = await EpisodicNode.get_by_group_ids(self.driver, [group_id])

        for edge in edges:
            await edge.delete(self.driver)
        for node in nodes:
            await node.delete(self.driver)
        for episode in episodes:
            await episode.delete(self.driver)

    async def delete_entity_edge(self, uuid: str):
        try:
            edge = await EntityEdge.get_by_uuid(self.driver, uuid)
            await edge.delete(self.driver)
        except EdgeNotFoundError as e:
            raise HTTPException(status_code=404, detail=e.message) from e

    async def delete_episodic_node(self, uuid: str):
        try:
            episode = await EpisodicNode.get_by_uuid(self.driver, uuid)
            await episode.delete(self.driver)
        except NodeNotFoundError as e:
            raise HTTPException(status_code=404, detail=e.message) from e


async def get_graphiti(settings: ZepEnvDep):
    driver = _create_driver(settings)
    llm_client = _create_llm_client(settings)
    embedder = _create_embedder(settings)

    client = ZepGraphiti(
        graph_driver=driver,
        llm_client=llm_client,
        embedder=embedder,
    )

    try:
        yield client
    finally:
        await client.close()


async def initialize_graphiti(settings: ZepEnvDep):
    driver = _create_driver(settings)
    llm_client = _create_llm_client(settings)
    embedder = _create_embedder(settings)

    client = ZepGraphiti(
        graph_driver=driver,
        llm_client=llm_client,
        embedder=embedder,
    )
    # FalkorDriver.__init__ fires build_indices_and_constraints() as a
    # background task. Just close the init client.
    await client.close()


def get_fact_result_from_edge(edge: EntityEdge):
    return FactResult(
        uuid=edge.uuid,
        name=edge.name,
        fact=edge.fact,
        valid_at=edge.valid_at,
        invalid_at=edge.invalid_at,
        created_at=edge.created_at,
        expired_at=edge.expired_at,
    )


ZepGraphitiDep = Annotated[ZepGraphiti, Depends(get_graphiti)]
