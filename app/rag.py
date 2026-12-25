"""回答生成（Claude API）。

検索でヒットした抜粋だけを根拠に回答させ、出典番号【n】を必ず付けさせる。
根拠がなければ「わからない」と答えさせる（ハルシネーション対策の基本形）。

ANTHROPIC_API_KEY 未設定の環境ではモック回答で動作する。
"""

from __future__ import annotations

import logging
import os

import anthropic

from .chunking import Chunk

logger = logging.getLogger(__name__)

# デモ用途のためコスト最優先で Haiku を使用
MODEL = "claude-haiku-5-5"
EFFORT = "medium"        # AIがどれだけ考えてから答えるか
MAX_OUTPUT_TOKENS = 4000  # 考える分も含む上限

SYSTEM_PROMPT = """\
あなたは社内ドキュメント検索アシスタントです。
ユーザーの質問に対し、与えられた「参照抜粋」だけを根拠に日本語で回答してください。

ルール:
- 回答の根拠となる箇所には必ず出典番号を【1】のように付けること
- 参照抜粋に書かれていないことは推測で補わない。根拠が見つからない場合は
  「ご提供のドキュメントからは確認できませんでした」と明確に answer すること
- 「はい」「いいえ」で答えられる質問には、結論から書く。続く文と食い違わせない
  （「はい、かかりません」は誤り。「いいえ、かかりません」と書く）
- 回答は簡潔に。箇条書きが適する場合は箇条書きを使う
- 数値・期限・条件は抜粋の記載を正確に引き写すこと
"""


class AnswerError(Exception):
    """AIの回答を得られなかった（混雑・設定の誤り・途中で切れた回答・回答の拒否など）。"""


def _format_context(hits: list[tuple[Chunk, float]]) -> str:
    blocks = []
    for i, (chunk, _score) in enumerate(hits, start=1):
        blocks.append(f"【{i}】{chunk.doc} / {chunk.location}\n{chunk.text}")
    return "\n\n---\n\n".join(blocks)


def generate_answer(question: str, hits: list[tuple[Chunk, float]]) -> tuple[str, bool]:
    """回答テキストと (AIを使ったか) を返す。回答を得られなければ AnswerError。"""
    if not hits:
        return "関連する記述がドキュメント内に見つかりませんでした。質問の言い換えをお試しください。", False

    if not os.environ.get("ANTHROPIC_API_KEY"):
        top = hits[0][0]
        return (
            "[モック回答（APIキー未設定）] 検索は実際に動作しています。"
            f"最も関連度が高い抜粋は【1】{top.doc} / {top.location} でした。"
            "実環境ではこの抜粋を根拠に Claude が回答を生成します。",
            False,
        )

    # IDリンク型APIキーは anthropic-workspace-id ヘッダーが必須のため、
    # 環境変数 ANTHROPIC_WORKSPACE_ID があれば付与する
    workspace_id = os.environ.get("ANTHROPIC_WORKSPACE_ID", "")
    client = anthropic.Anthropic(
        default_headers={"anthropic-workspace-id": workspace_id} if workspace_id else None,
    )
    try:
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_OUTPUT_TOKENS,
            output_config={"effort": EFFORT},
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": (
                    f"# 参照抜粋\n\n{_format_context(hits)}\n\n"
                    f"# 質問\n\n{question}"
                ),
            }],
        )
    except anthropic.APIError as exc:
        logger.exception("回答の生成に失敗")
        raise AnswerError from exc
    answer = "".join(block.text for block in response.content if block.type == "text").strip()
    # 途中で切れた回答は、条件や例外が抜けて誤解を招くため表示しない
    if response.stop_reason != "end_turn" or not answer:
        logger.error("回答が不完全: stop_reason=%s", response.stop_reason)
        raise AnswerError
    return answer, True
