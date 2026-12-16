import asyncio
import json
import logging
import re
import time
from typing import Any, AsyncIterator, Dict, List, Literal, Optional

import httpx
from pydantic import BaseModel, Field

from .schemas import DRUPrediction

logger = logging.getLogger("dru.vlm_reporter")

_DRU_SYSTEM_PROMPT = """你是一位资深的儿科骨龄与医学影像诊断辅助专家。
你将收到同一腕部 X 光片的两张视觉图像与结构化 CV 模型输出：
1. 第一张图像：Faster R-CNN 定位并裁剪出的尺桡骨远端（DRU）区域；
2. 第二张图像：NestedUNet 分割掩码叠加图（蓝色=尺骨 Ulna，绿色=桡骨 Radius）。

请结合临床 DRU（Distal Radius and Ulna）骨龄分级标准进行客观分析：
- 桡骨（Radius）二分类定义：
  - R0（label=0，对应传统分期 R1–R8）：桡骨远端骨骺未完全覆盖干骺端或骺线未闭合（未融合期）；
  - R1（label=1，对应传统分期 R9–R11）：桡骨远端骨骺与干骺端开始或已完成融合（融合成熟期）；
  - label=-1：分割掩码为空，未能提取有效桡骨区域。
- 尺骨（Ulna）二分类定义：
  - U0（label=0，对应传统分期 U1–U7）：尺骨远端骨骺未闭合（未融合期）；
  - U1（label=1，对应传统分期 U8–U9）：尺骨远端骨骺开始或已完成融合（融合成熟期）；
  - label=-1：分割掩码为空，未能提取有效尺骨区域。

严格要求：
1. 必须同时参照裁剪图、掩码叠加图与 CV 概率如实汇报，严禁凭空编造未观察到的骨折、病变或具体年龄数值。
2. 当检测到低置信度（<0.85）或分割缺失告警时，必须在 confidence_analysis 和 clinical_suggestions 中明确建议临床医师复核。
3. 仅输出合法 JSON，严格匹配如下 Schema，不要输出任何额外说明文字：
{
  "findings": {
    "radius_finding": "string",
    "ulna_finding": "string",
    "segmentation_quality": "string"
  },
  "dru_assessment": {
    "radius_stage": "string",
    "ulna_stage": "string",
    "maturity_summary": "string"
  },
  "confidence_analysis": "string",
  "clinical_suggestions": ["string"]
}"""

_DISCLAIMER = "本报告由 AI 多阶段视觉管线辅助生成，仅供临床医师参考，不可替代执业医师的最终影像诊断。"


class ImagingFindings(BaseModel):
    radius_finding: str
    ulna_finding: str
    segmentation_quality: str


class DRUAssessment(BaseModel):
    radius_stage: str
    ulna_stage: str
    maturity_summary: str


class StructuredClinicalReport(BaseModel):
    findings: ImagingFindings
    dru_assessment: DRUAssessment
    confidence_analysis: str
    clinical_suggestions: List[str] = Field(default_factory=list)
    disclaimer: str = _DISCLAIMER
    report_source: Literal["vlm", "rule_fallback"]
    vlm_model: Optional[str] = None
    vlm_latency_ms: float = 0.0


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class DRUReportGenerator:
    """Provider-agnostic OpenAI-compatible Vision LLM clinical report generator with deterministic fallback."""

    def __init__(
        self,
        api_base: str = "",
        api_key: str = "",
        model: str = "",
        timeout_s: float = 30.0,
    ) -> None:
        self.api_base = api_base.strip()
        self.api_key = api_key.strip()
        self.model = model.strip()
        self.timeout_s = float(timeout_s)

    @property
    def is_vlm_configured(self) -> bool:
        return bool(self.api_base and self.api_key and self.model)

    def _build_user_payload(
        self,
        prediction: DRUPrediction,
        roi_crop_b64: Optional[str],
        mask_overlay_b64: Optional[str],
    ) -> List[Dict[str, Any]]:
        cv_summary = {
            "bbox": prediction.bbox,
            "detection_score": prediction.detection_score,
            "radius_label": prediction.radius_label,
            "radius_probs": prediction.radius_probs,
            "ulna_label": prediction.ulna_label,
            "ulna_probs": prediction.ulna_probs,
            "needs_review": prediction.needs_review,
            "warnings": prediction.warnings,
        }
        content: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "以下为三阶段 CV 管线输出的结构化推理结果，请结合附带的检测裁剪图（图1）"
                    "与尺桡骨分割掩码叠加图（图2）生成标准 JSON 临床辅助报告：\n"
                    + json.dumps(cv_summary, ensure_ascii=False, indent=2)
                ),
            }
        ]
        if roi_crop_b64:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{roi_crop_b64}"},
                }
            )
        if mask_overlay_b64:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{mask_overlay_b64}"},
                }
            )
        return content

    def _call_vlm_once(self, user_content: List[Dict[str, Any]]) -> Dict[str, Any]:
        endpoint = f"{self.api_base.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": _DRU_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        resp = httpx.post(endpoint, headers=headers, json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        body = resp.json()
        raw_content = body["choices"][0]["message"]["content"]
        if isinstance(raw_content, list):
            raw_content = "".join(
                part.get("text", "") for part in raw_content if isinstance(part, dict)
            )
        cleaned = _strip_json_fences(str(raw_content))
        return json.loads(cleaned)

    def _generate_rule_fallback(
        self, prediction: DRUPrediction, latency_ms: float = 0.0
    ) -> StructuredClinicalReport:
        r_lbl = prediction.radius_label
        u_lbl = prediction.ulna_label
        r_conf = max(prediction.radius_probs) if prediction.radius_probs else 0.0
        u_conf = max(prediction.ulna_probs) if prediction.ulna_probs else 0.0

        if r_lbl == -1:
            r_finding = "未能从分割掩码中提取出有效桡骨远端连通区域。"
            r_stage = "R-Unknown（掩码缺失）"
        elif r_lbl == 0:
            r_finding = f"桡骨远端骨骺区域完整可见，形态提示尚未与干骺端融合（R0 概率 {r_conf:.2%}）。"
            r_stage = "R0（对应 DRU R1–R8 未融合期）"
        else:
            r_finding = f"桡骨远端骨骺与干骺端呈融合/成熟期表现（R1 概率 {r_conf:.2%}）。"
            r_stage = "R1（对应 DRU R9–R11 融合成熟期）"

        if u_lbl == -1:
            u_finding = "未能从分割掩码中提取出有效尺骨远端连通区域。"
            u_stage = "U-Unknown（掩码缺失）"
        elif u_lbl == 0:
            u_finding = f"尺骨远端骨骺区域清晰可见，形态提示处于未闭合阶段（U0 概率 {u_conf:.2%}）。"
            u_stage = "U0（对应 DRU U1–U7 未融合期）"
        else:
            u_finding = f"尺骨远端骨骺呈闭合/成熟期表现（U1 概率 {u_conf:.2%}）。"
            u_stage = "U1（对应 DRU U8–U9 融合成熟期）"

        if r_lbl != -1 and u_lbl != -1:
            seg_quality = (
                f"DRU 定位框置信度 {prediction.detection_score:.4f}，尺骨与桡骨掩码均成功提取并经最大连通域去噪。"
            )
        else:
            seg_quality = (
                f"DRU 定位框置信度 {prediction.detection_score:.4f}，存在前景掩码提取缺失，请检查原片视野与曝光。"
            )

        if r_lbl == -1 or u_lbl == -1:
            maturity_summary = "尺桡骨区域分割不完整，无法给出完整的双骨成熟度联合评估，建议人工介入。"
        elif r_lbl == 0 and u_lbl == 0:
            maturity_summary = "尺桡骨远端均处于未融合阶段（R0/U0），提示骨骼仍具备显著纵向生长潜力。"
        elif r_lbl == 1 and u_lbl == 0:
            maturity_summary = "桡骨远端进入融合期而尺骨尚处于未融合期（R1/U0），提示处于青春期后期骨成熟过渡阶段。"
        elif r_lbl == 1 and u_lbl == 1:
            maturity_summary = "尺桡骨远端均处于融合成熟期（R1/U1），提示手腕部骨骺发育已趋近成熟。"
        else:
            maturity_summary = "尺骨提示融合而桡骨未融合（R0/U1，非典型组合），强烈建议结合原片核验骨骺线细节。"

        if prediction.needs_review:
            conf_analysis = (
                f"本次推理触发人工复核告警（{'; '.join(prediction.warnings)}），"
                f"检测置信度={prediction.detection_score:.4f}，Radius 置信度={r_conf:.4f}，Ulna 置信度={u_conf:.4f}。"
            )
            suggestions = [
                "当前病例已自动进入人工复核队列（PENDING_REVIEW），请由放射科或骨龄专科医师对照原片确认。",
                "若存在摆位偏斜或曝光不足，建议核查原始 DR 图像质量后提交最终审定结论。",
            ]
        else:
            conf_analysis = (
                f"各阶段置信度均高于复核阈值：检测={prediction.detection_score:.4f}，"
                f"Radius={r_conf:.4f}，Ulna={u_conf:.4f}，状态机已自动放行（AUTO_APPROVED）。"
            )
            suggestions = [
                "AI 分级结果置信度较高，可供临床结合实足年龄与生长曲线综合判读。",
                "如临床症状与影像自动分级存在偏差，可随时调取掩码叠加图复核。",
            ]

        return StructuredClinicalReport(
            findings=ImagingFindings(
                radius_finding=r_finding,
                ulna_finding=u_finding,
                segmentation_quality=seg_quality,
            ),
            dru_assessment=DRUAssessment(
                radius_stage=r_stage,
                ulna_stage=u_stage,
                maturity_summary=maturity_summary,
            ),
            confidence_analysis=conf_analysis,
            clinical_suggestions=suggestions,
            disclaimer=_DISCLAIMER,
            report_source="rule_fallback",
            vlm_model=None,
            vlm_latency_ms=round(latency_ms, 2),
        )

    def generate(
        self,
        prediction: DRUPrediction,
        roi_crop_b64: Optional[str] = None,
        mask_overlay_b64: Optional[str] = None,
    ) -> StructuredClinicalReport:
        if not self.is_vlm_configured:
            return self._generate_rule_fallback(prediction)

        user_content = self._build_user_payload(prediction, roi_crop_b64, mask_overlay_b64)
        t0 = time.perf_counter()
        last_exc: Optional[Exception] = None

        for attempt in range(2):
            try:
                parsed = self._call_vlm_once(user_content)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return StructuredClinicalReport(
                    findings=ImagingFindings(**parsed["findings"]),
                    dru_assessment=DRUAssessment(**parsed["dru_assessment"]),
                    confidence_analysis=str(parsed["confidence_analysis"]),
                    clinical_suggestions=[str(s) for s in parsed.get("clinical_suggestions", [])],
                    disclaimer=_DISCLAIMER,
                    report_source="vlm",
                    vlm_model=self.model,
                    vlm_latency_ms=round(latency_ms, 2),
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                last_exc = exc
                logger.warning("VLM response parse failed on attempt %d: %s", attempt + 1, exc)
            except Exception as exc:
                last_exc = exc
                logger.warning("VLM request failed on attempt %d: %s", attempt + 1, exc)
                break

        latency_ms = (time.perf_counter() - t0) * 1000.0
        logger.warning("Falling back to rule-based clinical report due to: %s", last_exc)
        return self._generate_rule_fallback(prediction, latency_ms=latency_ms)

    @staticmethod
    def _build_rule_chat_reply(case: Dict[str, Any], message: str) -> str:
        r_lbl = case.get("ai_radius_label", -1)
        u_lbl = case.get("ai_ulna_label", -1)
        r_probs = case.get("ai_radius_probs") or [0.0, 0.0]
        u_probs = case.get("ai_ulna_probs") or [0.0, 0.0]
        r_conf = max(r_probs) if r_probs else 0.0
        u_conf = max(u_probs) if u_probs else 0.0
        det_score = float(case.get("detection_score", 0.0))
        warnings = case.get("warnings") or []
        report = case.get("report") or {}
        maturity = (report.get("dru_assessment") or {}).get("maturity_summary", "暂无成熟度总结")
        status = case.get("status", "UNKNOWN")

        r_text = "掩码缺失" if r_lbl == -1 else f"R{r_lbl}（置信度 {r_conf:.1%}）"
        u_text = "掩码缺失" if u_lbl == -1 else f"U{u_lbl}（置信度 {u_conf:.1%}）"
        q = message.strip()

        if any(k in q for k in ("复核", "告警", "置信度", "原因", "为什么")):
            warn_str = "；".join(warnings) if warnings else "未触发低置信度告警（各项均 >= 0.85）"
            return (
                f"当前病例（状态 {status}）的定量评估如下：\n"
                f"1. 定位与分割：Faster R-CNN 定位置信度 {det_score:.2%}，桡骨 {r_text}，尺骨 {u_text}。\n"
                f"2. 告警明细：{warn_str}。\n"
                "3. 复核建议：请在中间工作台开启「SVG 轮廓」与「卷帘对比」，确认尺桡骨骨骺线边缘是否完整包络；"
                "若存在定位偏移，可切换到「全图定位 (ROI)」微调 ROI 框并重新推理。"
            )

        if any(k in q for k in ("家长", "通俗", "解读", "怎么说")):
            return (
                f"【家长沟通参考话术】\n"
                f"从本次腕部 X 光片重点观察尺骨和桡骨远端来看，目前 AI 辅助评估结果为桡骨 {r_text}、尺骨 {u_text}。"
                f"通俗来说：{maturity}\n"
                f"需要说明的是，骨龄只是评估生长发育节奏的参考指标之一，最终结论仍需由临床医生结合孩子身高曲线与实足年龄综合判断。"
            )

        if any(k in q for k in ("纠偏", "尺骨", "桡骨", "对比", "建议")):
            return (
                f"【尺桡骨分期纠偏要点】\n"
                f"- 桡骨（当前 {r_text}）：R0 表示远端骨骺尚未完全融合（仍有生长空间），R1 表示骨骺线已开始或完成融合。\n"
                f"- 尺骨（当前 {u_text}）：U0 表示尺骨茎突及远端骨骺未闭合，U1 表示进入融合/成熟期。\n"
                f"- 操作指引：建议调节窗宽（亮度/对比度）或反色负片观察骨骺线透亮带；"
                f"若需修改，请在右侧选择「人工纠偏」提交最终 R/U 分级以写入微调反馈数据集。"
            )

        return (
            f"病例 {case.get('filename', '')}（{status}）摘要：\n"
            f"- 桡骨：{r_text}｜尺骨：{u_text}｜ROI 置信度：{det_score:.2%}\n"
            f"- 综合评估：{maturity}\n"
            f"- 告警状态：{'；'.join(warnings) if warnings else '无异常告警'}\n"
            "你可以继续向我提问，例如「解释复核告警原因」「生成家长通俗解读」或「尺桡骨纠偏要点」。"
        )

    @staticmethod
    def _build_chat_system_prompt(case: Dict[str, Any]) -> str:
        summary = {
            "case_id": case.get("case_id"),
            "filename": case.get("filename"),
            "status": case.get("status"),
            "detection_score": case.get("detection_score"),
            "bbox": case.get("bbox"),
            "ai_radius_label": case.get("ai_radius_label"),
            "ai_radius_probs": case.get("ai_radius_probs"),
            "ai_ulna_label": case.get("ai_ulna_label"),
            "ai_ulna_probs": case.get("ai_ulna_probs"),
            "warnings": case.get("warnings"),
            "report": case.get("report"),
        }
        return (
            "你是一位儿科骨龄与医学影像审阅助手，正在协助放射科医师审核 DRU（尺骨/桡骨）分级病例。\n"
            "请严格基于以下病例结构化推理数据与可选图像回答医师问题，不得编造未观察到的骨折或具体骨龄岁数，回答应简洁、专业、可操作：\n"
            + json.dumps(summary, ensure_ascii=False)
        )

    async def stream_case_chat(
        self,
        case: Dict[str, Any],
        message: str,
        history: Optional[List[Dict[str, str]]] = None,
        roi_crop_b64: Optional[str] = None,
        mask_overlay_b64: Optional[str] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """Stream clinical Q&A events (`meta` / `delta` / `done`) for a specific review case."""
        total_chars = 0
        if self.is_vlm_configured:
            yield {
                "event": "meta",
                "data": {"source": "vlm", "model": self.model},
            }
            messages: List[Dict[str, Any]] = [
                {"role": "system", "content": self._build_chat_system_prompt(case)}
            ]
            for turn in (history or [])[-6:]:
                role = turn.get("role")
                content = str(turn.get("content", "")).strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content})

            user_content: List[Dict[str, Any]] = [{"type": "text", "text": message}]
            if roi_crop_b64:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{roi_crop_b64}"},
                    }
                )
            if mask_overlay_b64:
                user_content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{mask_overlay_b64}"},
                    }
                )
            messages.append({"role": "user", "content": user_content})

            endpoint = f"{self.api_base.rstrip('/')}/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "temperature": 0.2,
                "stream": True,
                "messages": messages,
            }
            emitted_any = False
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                    async with client.stream(
                        "POST", endpoint, headers=headers, json=payload
                    ) as resp:
                        resp.raise_for_status()
                        async for raw_line in resp.aiter_lines():
                            line = raw_line.strip()
                            if not line or not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk_obj = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            choices = chunk_obj.get("choices") or []
                            if not choices:
                                continue
                            delta = (choices[0].get("delta") or {}).get("content")
                            if delta:
                                emitted_any = True
                                delta_str = str(delta)
                                total_chars += len(delta_str)
                                yield {"event": "delta", "data": {"content": delta_str}}
                if emitted_any:
                    yield {
                        "event": "done",
                        "data": {"finish_reason": "stop", "chars": total_chars},
                    }
                    return
            except Exception as exc:
                logger.warning("VLM streaming chat failed, falling back to rules: %s", exc)
                if emitted_any:
                    yield {
                        "event": "done",
                        "data": {"finish_reason": "error", "chars": total_chars},
                    }
                    return

        yield {
            "event": "meta",
            "data": {"source": "rule_fallback", "model": None},
        }
        reply = self._build_rule_chat_reply(case, message)
        chunk_size = 14
        for idx in range(0, len(reply), chunk_size):
            piece = reply[idx : idx + chunk_size]
            total_chars += len(piece)
            yield {"event": "delta", "data": {"content": piece}}
            await asyncio.sleep(0.01)

        yield {
            "event": "done",
            "data": {"finish_reason": "stop", "chars": total_chars},
        }
