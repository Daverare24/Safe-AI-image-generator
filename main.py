from io import BytesIO
import requests
import streamlit as st
from huggingface_hub import InferenceClient
import config

MODEL_ID = "stabilityai/stable-diffusion-3-medium-diffusers"
FILTER_API_URL = "https://filters-zeta.vercel.app/api/filter"

ENHANCE_SYS = (
    "Improve prompts for text-to-image. Return ONLY the enhanced prompt. "
    "Add subject, style, lighting, camera angle, background, colors. Keep it safe."
)

# This is only for image quality guidance, not safety filtering
NEGATIVE = "low quality, blurry, distorted, watermark, text, cropped"

img_client = InferenceClient(
    provider="hf-inference",
    api_key=config.HF_API_KEY
)

def check_prompt_with_filter_api(prompt: str):
    try:
        response = requests.post(
            FILTER_API_URL,
            json={"prompt": prompt},
            timeout=10,
        )

        response.raise_for_status()
        data = response.json()

        if not isinstance(data, dict):
            return {
                "ok": False,
                "reason": "Invalid filter API response."
            }

        return data

    except requests.exceptions.Timeout:
        return {
            "ok": False,
            "reason": "Filter API request timed out."
        }

    except requests.exceptions.RequestException as e:
        return {
            "ok": False,
            "reason": f"Filter API request failed: {str(e)}"
        }


def enhance_prompt(raw: str) -> str:
    """
    Enhances a raw image prompt using your HF text model helper.
    Falls back to the original prompt if enhancement fails.
    """
    try:
        from hf import generate_response

        out = generate_response(
            system_prompt=ENHANCE_SYS,
            user_prompt=raw,
            max_new_tokens=120,
            temperature=0.7,
        )

        return (out or raw).strip()

    except Exception as e:
        st.warning(f"Prompt enhancement failed: {e}")
        return raw.strip()


def gen_image(prompt: str):
    """
    Generates an image using Hugging Face inference API.
    Returns: (image, error_message)
    """

    filter_result = check_prompt_with_filter_api(prompt)

    if not filter_result.get("ok"):
        return (
            None,
            f"⚠️ Prompt blocked by safety filter. "
            f"{filter_result.get('reason', 'Unsafe prompt')}"
        )

    try:
        image = img_client.text_to_image(
            prompt=prompt,
            negative_prompt=NEGATIVE,
            model=MODEL_ID,
        )

        return image, None

    except Exception as e:
        msg = str(e)

        # Some providers don't support negative_prompt
        if "negative_prompt" in msg or "Unexpected keyword" in msg:
            try:
                image = img_client.text_to_image(
                    prompt=prompt,
                    model=MODEL_ID,
                )

                return image, None

            except Exception as e2:
                msg = str(e2)

        # Credits / billing issue
        if any(x in msg for x in ["402", "Payment Required", "pre-paid credits"]):
            return (
                None,
                "❌ Image backend requires credits or model "
                "is not available on hf-inference.\n\n"
                f"Raw error: {msg}"
            )

        # Model missing
        if "404" in msg or "Not Found" in msg:
            return (
                None,
                f"❌ Model not found: {MODEL_ID}\n\nRaw error: {msg}"
            )

        # Generic error fallback
        return (
            None,
            f"❌ Image generation failed.\n\nRaw error: {msg}"
        )


def pil_to_bytes(img):
    """
    Converts PIL image to PNG bytes.
    """
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()