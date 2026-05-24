from io import BytesIO
import requests
import streamlit as st
from huggingface_hub import InferenceClient
import config


MODEL_ID = "stabilityai/stable-diffusion-3-medium-diffusers"

FILTER_API_URL = (
    "https://filters-zeta.vercel.app/api/filter"
)

ENHANCE_SYS = (
    "Improve prompts for text-to-image. "
    "Return ONLY the enhanced prompt. "
    "Add subject, style, lighting, "
    "camera angle, background, colors. "
    "Keep it safe."
)

# This is only for image quality guidance,
# not safety filtering
NEGATIVE = (
    "low quality, blurry, distorted, "
    "watermark, text, cropped"
)


img_client = InferenceClient(
    provider="hf-inference",
    api_key=config.HF_API_KEY
)


def check_prompt_with_filter_api(
    prompt: str
):
    try:

        response = requests.post(
            FILTER_API_URL,
            json={
                "prompt": prompt
            },
            timeout=10,
        )

        response.raise_for_status()

        data = response.json()

        if not isinstance(data, dict):
            return {
                "ok": False,
                "reason":
                    "Invalid filter API response."
            }

        return data

    except requests.exceptions.Timeout:

        return {
            "ok": False,
            "reason":
                "Filter API request timed out."
        }

    except requests.exceptions.RequestException as e:

        return {
            "ok": False,
            "reason":
                f"Filter API request failed: {str(e)}"
        }


def enhance_prompt(raw: str) -> str:

    try:

        from hf import generate_response

        out = generate_response(
            system_prompt=ENHANCE_SYS,
            user_prompt=raw,
            max_new_tokens=120,
            temperature=0.7,
        )

        return (
            out or raw
        ).strip()

    except Exception as e:

        st.warning(
            f"Prompt enhancement failed: {e}"
        )

        return raw.strip()


def gen_image(prompt: str):

    filter_result = (
        check_prompt_with_filter_api(
            prompt
        )
    )

    if not filter_result.get("ok"):

        return (
            None,
            f"⚠️ Prompt blocked by safety "
            f"filter. "
            f"{filter_result.get('reason', 'Unsafe prompt')}"
        )

    try:

        return img_client.text_to_image(
            prompt=prompt,
            negative_prompt=NEGATIVE,
            model=MODEL_ID,
        ), None

    except Exception as e:

        msg = str(e)

        if (
            "negative_prompt" in msg
            or
            "Unexpected keyword" in msg
        ):

            try:

                return img_client.text_to_image(
                    prompt=prompt,
                    model=MODEL_ID,
                ), None

            except Exception as e2:

                msg = str(e2)

        if any(
            x in msg
            for x in [
                "402",
                "Payment Required",
                "pre-paid credits"
            ]
        ):

            return (
                None,
                "❌ Image backend requires "
                "credits or model not "
                "available on "
                "hf-inference.\n\n"
                "Raw error: " + msg
            )

        if (
            "404" in msg
            or
            "Not Found" in msg
        ):

            return (
                None,
                "❌ Model not served on this "
                "provider route "
                "(hf-inference).\n\n"
                "Raw error: " + msg
            )

        return (
            None,
            "Error during image generation: "
            + msg
        )


def pil_to_bytes(img):

    buf = BytesIO()

    img.save(
        buf,
        format="PNG"
    )

    buf.seek(0)

    return buf.getvalue()


def main():

    st.set_page_config(
        page_title=
            "Safe AI Image Generator",
        layout="centered"
    )

    st.title(
        "🖼️ Safe AI Image Generator"
    )

    st.info(
        "Flow: Enter a prompt > "
        "enhance it > "
        "check it using the deployed "
        "safety API > "
        "generate the image."
    )

    with st.form("image_form"):

        user_prompt = st.text_area(
            "Enter your image prompt",
            height=120,
            placeholder=
                "A futuristic cyberpunk "
                "city at sunset..."
        )

        submitted = (
            st.form_submit_button(
                "Generate Image"
            )
        )

    if submitted:

        if not user_prompt.strip():

            st.warning(
                "Please enter a prompt."
            )

            return

        with st.spinner(
            "Enhancing prompt..."
        ):

            enhanced_prompt = (
                enhance_prompt(
                    user_prompt
                )
            )

        st.subheader(
            "Enhanced Prompt"
        )

        st.code(
            enhanced_prompt,
            language="text"
        )

        with st.spinner(
            "Generating image..."
        ):

            image, error = gen_image(
                enhanced_prompt
            )

        if error:

            st.error(error)

            return

        st.image(
            image,
            caption="Generated Image",
            use_container_width=True
        )

        img_bytes = pil_to_bytes(
            image
        )

        st.download_button(
            label="📥 Download Image",
            data=img_bytes,
            file_name=
                "generated_image.png",
            mime="image/png"
        )


if __name__ == "__main__":
    main()