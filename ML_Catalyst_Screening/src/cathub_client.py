from __future__ import annotations

import ast
import time
from typing import Any

import pandas as pd
import requests

from .config import CATALYSIS_HUB_GRAPHQL


QUERY = """
query HERReactions($first: Int, $after: String) {
  reactions(products: "~Hstar", first: $first, after: $after) {
    totalCount
    pageInfo {
      hasNextPage
      endCursor
    }
    edges {
      node {
        id
        chemicalComposition
        surfaceComposition
        facet
        sites
        reactants
        products
        reactionEnergy
        activationEnergy
        publication {
          title
          year
          doi
        }
      }
    }
  }
}
"""


def _post_graphql(query: str, variables: dict[str, Any]) -> dict[str, Any]:
    response = requests.post(
        CATALYSIS_HUB_GRAPHQL,
        json={"query": query, "variables": variables},
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()
    if "errors" in payload:
        raise RuntimeError(payload["errors"])
    return payload["data"]


def _parse_mapping(value: Any) -> dict[str, float]:
    if isinstance(value, dict):
        return {str(key): float(val) for key, val in value.items()}
    try:
        parsed = ast.literal_eval(str(value))
    except (SyntaxError, ValueError):
        return {}
    if not isinstance(parsed, dict):
        return {}
    out: dict[str, float] = {}
    for key, val in parsed.items():
        try:
            out[str(key)] = float(val)
        except (TypeError, ValueError):
            return {}
    return out


def is_strict_hstar_row(row: pd.Series | dict[str, Any]) -> bool:
    get = row.get if isinstance(row, dict) else row.get
    products = _parse_mapping(get("products", {}))
    reactants = _parse_mapping(get("reactants", {}))
    return products == {"Hstar": 1.0} and reactants == {"star": 1.0, "H2gas": 0.5}


def filter_strict_hstar_rows(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    mask = df.apply(is_strict_hstar_row, axis=1)
    return df.loc[mask].reset_index(drop=True)


def fetch_her_adsorption(limit: int = 1200, page_size: int = 100) -> pd.DataFrame:
    """Fetch strict single-H* adsorption rows from Catalysis-Hub GraphQL."""
    rows: list[dict[str, Any]] = []
    cursor = None

    while len(rows) < limit:
        variables = {"first": min(page_size, limit - len(rows)), "after": cursor}
        data = _post_graphql(QUERY, variables)
        reactions = data["reactions"]

        for edge in reactions["edges"]:
            node = edge["node"]
            publication = node.pop("publication", None) or {}
            node["publication_title"] = publication.get("title")
            node["publication_year"] = publication.get("year")
            node["publication_doi"] = publication.get("doi")
            rows.append(node)

        page_info = reactions["pageInfo"]
        if not page_info["hasNextPage"]:
            break
        cursor = page_info["endCursor"]
        time.sleep(0.2)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df = df.rename(columns={"reactionEnergy": "delta_g_h"})
    df = filter_strict_hstar_rows(df)
    df = df.dropna(subset=["chemicalComposition", "delta_g_h"])
    df = df.drop_duplicates(
        subset=["chemicalComposition", "surfaceComposition", "facet", "sites", "delta_g_h"]
    )
    return df.reset_index(drop=True)
