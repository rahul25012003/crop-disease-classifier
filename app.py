"""
Streamlit web app for crop disease classification.
Run with: streamlit run app.py
"""

import streamlit as st
import os
import tempfile
from PIL import Image

from model.predict import load_model, predict, get_treatment, format_class_name
from config import CLASS_NAMES

st.set_page_config(
    page_title="Crop Disease Classifier",
    page_icon="🌿",
    layout="wide",
)


@st.cache_resource
def get_model():
    """Load model once and cache it."""
    return load_model()


def main():
    st.title("Crop Disease Image Classifier")
    st.markdown(
        "Upload a photo of a crop leaf to identify potential diseases "
        "and get treatment recommendations."
    )
    st.markdown("---")

    # sidebar info
    with st.sidebar:
        st.header("About")
        st.write(
            "This tool uses a MobileNetV2 CNN trained on the PlantVillage "
            "dataset to classify crop diseases from leaf images."
        )
        st.write(f"**Supported classes:** {len(CLASS_NAMES)}")
        st.write("**Model accuracy:** ~94%")
        st.markdown("---")
        st.caption("Built with TensorFlow & Streamlit")

    # file upload
    uploaded_file = st.file_uploader(
        "Choose a leaf image...",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear photo of a single crop leaf",
    )

    if uploaded_file is not None:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Uploaded Image")
            image = Image.open(uploaded_file)
            st.image(image, use_container_width=True)

        with col2:
            st.subheader("Diagnosis")

            # save to temp file for prediction
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            try:
                with st.spinner("Analyzing image..."):
                    model = get_model()
                    results = predict(model, tmp_path, top_k=3)

                # show top prediction prominently
                top_name, top_conf = results[0]
                display_name = format_class_name(top_name)
                treatment = get_treatment(top_name)

                if "healthy" in top_name.lower():
                    st.success(f"**{display_name}**")
                else:
                    st.warning(f"**{display_name}**")

                st.metric("Confidence", f"{top_conf * 100:.1f}%")
                st.markdown("**Recommendation:**")
                st.info(treatment)

                # show other predictions
                st.markdown("---")
                st.markdown("**Other possibilities:**")
                for name, conf in results[1:]:
                    display = format_class_name(name)
                    st.write(f"- {display}: {conf * 100:.1f}%")

            finally:
                os.unlink(tmp_path)

    else:
        # placeholder when no image uploaded
        st.info("👆 Upload a leaf image to get started.")
        st.markdown(
            "**Supported crops:** Apple, Blueberry, Cherry, Corn, Grape, "
            "Orange, Peach, Pepper, Potato, Raspberry, Soybean, Squash, "
            "Strawberry, Tomato"
        )


if __name__ == "__main__":
    main()
