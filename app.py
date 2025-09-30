import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import io
import os
from datetime import datetime

st.set_page_config(
    page_title="Brain Tumor Analysis",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"  
)

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
        background-color: #f0f2f6;
        text-align: center;
    }
    .positive {
        border-left: 5px solid #ff4b4b;
    }
    .negative {
        border-left: 5px solid #00cc96;
    }
    .prediction-text {
        font-size: 1.5rem;
        font-weight: bold;
    }
    .confidence-bar {
        height: 20px;
        background-color: #e0e0e0;
        border-radius: 10px;
        margin: 10px 0;
    }
    .confidence-fill {
        height: 100%;
        border-radius: 10px;
        text-align: center;
        color: white;
        font-weight: bold;
    }
    .centered-container {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        text-align: center;
    }
    .centered-content {
        display: flex;
        justify-content: center;
        align-items: center;
        flex-direction: column;
    }
    .small-image {
        max-width: 300px;
        margin: 0 auto;
    }
    .stButton button {
        display: block;
        margin: 0 auto;
    }
</style>
""", unsafe_allow_html=True)

class BrainTumorAnalyzer:
    def __init__(self):
        self.classification_model = None
        self.segmentation_model = None
        self.load_models()
    
    def load_models(self):
        try:
            classification_path = 'models/vgg_model.h5'
            if os.path.exists(classification_path):
                self.classification_model = tf.keras.models.load_model(classification_path)
            else:
                st.sidebar.error(f"❌ Classification model file not found!")
            
            segmentation_path = 'models/brain_segmentation_model.h5'
            if os.path.exists(segmentation_path):
                self.segmentation_model = tf.keras.models.load_model(
                    segmentation_path, 
                    compile=False
                )
            else:
                st.sidebar.error(f"❌ Segmentation model file not found!")
                
        except Exception as e:
            st.sidebar.error(f"Error loading models: {str(e)}")
    
    def preprocess_classification_image(self, image):
        image = image.resize((224, 224))
        img_array = np.array(image)
        
        if len(img_array.shape) == 2: 
            img_array = np.stack([img_array] * 3, axis=-1)
        
        img_array = img_array.astype('float32') / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def preprocess_segmentation_image(self, image):
        if self.segmentation_model and hasattr(self.segmentation_model, 'input_shape'):
            input_shape = self.segmentation_model.input_shape
            target_size = (input_shape[2], input_shape[1])
            expected_channels = input_shape[3]
        else:
            target_size = (256, 256) 
            expected_channels = 1  
        
        image_resized = image.resize(target_size, Image.Resampling.LANCZOS)
        img_array = np.array(image_resized)
        
        if expected_channels == 1 and len(img_array.shape) == 3:  
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        elif expected_channels == 3 and len(img_array.shape) == 2: 
            img_array = np.stack([img_array] * 3, axis=-1)
        
        img_array = img_array.astype('float32')
        
        if img_array.max() > 1.0:  
            img_array = img_array / 255.0
        
        if len(img_array.shape) == 2: 
            img_array = np.expand_dims(img_array, axis=(0, -1)) 
        else: 
            img_array = np.expand_dims(img_array, axis=0) 
        
        return img_array
    
    def predict_classification(self, image):
        if self.classification_model is None:
            return None, None
        
        try:
            processed_image = self.preprocess_classification_image(image)
            predictions = self.classification_model.predict(processed_image, verbose=0)
            
            if len(predictions[0]) == 1:
                tumor_probability = float(predictions[0][0])
                no_tumor_probability = 1.0 - tumor_probability
            else:
                tumor_probability = float(predictions[0][1]) 
                no_tumor_probability = float(predictions[0][0]) 
            
            return tumor_probability, no_tumor_probability
            
        except Exception as e:
            st.sidebar.error(f"Error in classification prediction: {str(e)}")
            return None, None
    
    def predict_segmentation(self, image):
        if self.segmentation_model is None:
            return None
        
        try:
            processed_image = self.preprocess_segmentation_image(image)
            segmentation_output = self.segmentation_model.predict(processed_image, verbose=0)
            
            if len(segmentation_output.shape) == 4:
                if segmentation_output.shape[3] == 1:  
                    mask = segmentation_output[0, :, :, 0]
                elif segmentation_output.shape[3] == 2: 
                    mask = segmentation_output[0, :, :, 1] 
                else: 
                    mask = segmentation_output[0, :, :, 0] 
            else:
                mask = segmentation_output[0]  
            
            thresholds = [0.1, 0.3, 0.5, 0.7]
            best_threshold = 0.5
            max_tumor_pixels = 0
            
            for threshold in thresholds:
                binary_mask = (mask > threshold).astype(np.uint8) * 255
                tumor_pixels = np.sum(binary_mask > 0)
                
                if tumor_pixels > max_tumor_pixels and tumor_pixels > 0:
                    max_tumor_pixels = tumor_pixels
                    best_threshold = threshold
            
            binary_mask = (mask > best_threshold).astype(np.uint8) * 255
            
            return binary_mask
            
        except Exception as e:
            st.sidebar.error(f"❌ Error in segmentation prediction: {str(e)}")
            return None

def create_confidence_bar(confidence, label, color):
    confidence_pct = confidence * 100
    bar_html = f"""
    <div style="margin: 10px 0; text-align: center;">
        <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
            <span style="margin: 0 auto;">{label}</span>
        </div>
        <div style="display: flex; justify-content: center; margin-bottom: 5px;">
            <span>{confidence_pct:.1f}%</span>
        </div>
        <div class="confidence-bar" style="margin: 0 auto; width: 80%;">
            <div class="confidence-fill" style="width: {confidence_pct}%; background-color: {color};">
                {confidence_pct:.1f}%
            </div>
        </div>
    </div>
    """
    return bar_html

def create_segmentation_visualization(original_image, segmentation_mask):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
    ax1.imshow(original_image, cmap='gray')
    ax1.set_title('Original MRI', fontsize=12, fontweight='bold')
    ax1.axis('off')
    ax2.imshow(segmentation_mask, cmap='hot')
    ax2.set_title('Tumor Segmentation', fontsize=12, fontweight='bold')
    ax2.axis('off')
    mask_size = segmentation_mask.shape[:2][::-1]
    resized_original = original_image.resize(mask_size, Image.Resampling.LANCZOS)
    original_array = np.array(resized_original)
    if len(original_array.shape) == 3:
        original_array = cv2.cvtColor(original_array, cv2.COLOR_RGB2GRAY)
    ax3.imshow(original_array, cmap='gray')
    colored_mask = np.zeros((*segmentation_mask.shape, 3))
    colored_mask[segmentation_mask > 0] = [1, 0, 0]
    ax3.imshow(colored_mask, alpha=0.5)
    ax3.set_title('Segmentation Overlay', fontsize=12, fontweight='bold')
    ax3.axis('off')
    plt.tight_layout()
    return fig

def main():
    st.markdown('<h1 class="main-header">🧠 Brain Tumor Analysis System</h1>', unsafe_allow_html=True)
    
    st.markdown('<div class="centered-container">', unsafe_allow_html=True)
    
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = BrainTumorAnalyzer()
    analyzer = st.session_state.analyzer
    single_image_analysis(analyzer)
    
    st.markdown('</div>', unsafe_allow_html=True)

def single_image_analysis(analyzer):
    st.header("Upload MRI Image for Analysis")
    
    st.markdown('<div class="centered-content">', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose a brain MRI image",
        type=['jpg', 'jpeg', 'png', 'tif', 'tiff'],
        help="Upload a brain MRI scan for analysis"
    )
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        
        st.markdown('<div class="small-image">', unsafe_allow_html=True)
        st.image(image, use_container_width=False, width=300)
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="centered-content">', unsafe_allow_html=True)
        st.write(f"Format: {image.format}")
        st.write(f"Size: {image.size}")
        st.write(f"Mode: {image.mode}")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.subheader("Analysis Options")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            perform_classification = st.checkbox("Perform Tumor Classification", value=True)
            perform_segmentation = st.checkbox("Perform Tumor Segmentation", value=True)
            
            analyze_button = st.button("🔍 Analyze Image", type="primary", use_container_width=True)
        
        if analyze_button:
            with st.spinner("Analyzing image..."):
                analyze_single_image(analyzer, image, perform_classification, perform_segmentation)
    
    st.markdown('</div>', unsafe_allow_html=True)

def analyze_single_image(analyzer, image, perform_classification, perform_segmentation):
    st.markdown('<div class="centered-content">', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.subheader("Results")
        
        if perform_classification:
            tumor_prob, no_tumor_prob = analyzer.predict_classification(image)
            if tumor_prob is not None:
                has_tumor = tumor_prob > 0.5
                result_class = "positive" if has_tumor else "negative"
                result_text = "Tumor Detected 🚨" if has_tumor else "No Tumor Detected ✅"
                result_color = "#ff4b4b" if has_tumor else "#00cc96"
                
                st.markdown(f"""
                <div class="result-box {result_class}">
                    <div class="prediction-text" style="color: {result_color};">
                        {result_text}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(create_confidence_bar(tumor_prob, "Tumor Probability", "#ff4b4b"), unsafe_allow_html=True)
                st.markdown(create_confidence_bar(no_tumor_prob, "No Tumor Probability", "#00cc96"), unsafe_allow_html=True)
                
                st.markdown('<div class="info-text">', unsafe_allow_html=True)
                st.info(f"Confidence: {max(tumor_prob, no_tumor_prob)*100:.2f}%")
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.error("Classification failed.")
        
        if perform_segmentation:
            segmentation_mask = analyzer.predict_segmentation(image)
            if segmentation_mask is not None:
                st.subheader("Segmentation Results")
                
                st.markdown('<div class="centered-content">', unsafe_allow_html=True)
                fig = create_segmentation_visualization(image, segmentation_mask)
                st.pyplot(fig)
                st.markdown('</div>', unsafe_allow_html=True)
                
                tumor_pixels = np.sum(segmentation_mask > 0)
                total_pixels = segmentation_mask.size
                tumor_percentage = (tumor_pixels / total_pixels) * 100
                
                st.markdown('<div class="centered-content">', unsafe_allow_html=True)
                if tumor_pixels > 0:
                    st.success(f"""
                    Tumor area: {tumor_pixels:,} pixels
                    Total area: {total_pixels:,} pixels  
                    Tumor coverage: {tumor_percentage:.2f}%
                    """)
                else:
                    st.warning(f"""
                    Tumor area: {tumor_pixels:,} pixels
                    Total area: {total_pixels:,} pixels  
                    Tumor coverage: {tumor_percentage:.2f}%
                    """)
                st.markdown('</div>', unsafe_allow_html=True)
                
                st.markdown('<div class="centered-content">', unsafe_allow_html=True)
                mask_pil = Image.fromarray(segmentation_mask)
                buf = io.BytesIO()
                mask_pil.save(buf, format='PNG')
                buf.seek(0)
                st.download_button(
                    label="📥 Download Segmentation Mask",
                    data=buf,
                    file_name=f"segmentation_mask_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                    mime="image/png",
                    use_container_width=True
                )
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.error("Segmentation failed.")
    
    st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()