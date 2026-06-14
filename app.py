import streamlit as st
import numpy as np
import cv2
from PIL import Image
import io

from image_process import apply_perspective_warp, apply_clahe, apply_denoising, apply_sharpening, apply_adaptive_binarization

MAX_FILE_SIZE_MB = 10
MAX_PIXELS = 5000 * 5000

def main():
    st.set_page_config(layout="wide")

    st.title("✨ 영상처리 기반 문서 가독성 향상 시스템")
    st.write("이미지를 업로드하고 최적의 가독성을 위한 파라미터를 조절해보세요.")

    uploaded_file = st.sidebar.file_uploader(
        "이미지 업로드...",
        type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file is not None:
        file_size = uploaded_file.size / (1024*1024)
        if file_size > MAX_FILE_SIZE_MB:
            st.error(f"파일 용량 초과 ({file_size:.1f}MB / 제한: {MAX_FILE_SIZE_MB}MB)")
            return
        
        try:
            image = Image.open(uploaded_file)
            img_array = np.array(image)
            
            width, height = image.size
            if width * height > MAX_PIXELS:
                st.error("해상도 제한 초과")
                return

            st.success("✅ 이미지를 성공적으로 불러왔습니다!")

            # 문서 정렬 및 회전 파라미터
            st.sidebar.markdown("### 📐 문서 정렬 및 회전")
            use_warp = st.sidebar.checkbox("원근 변환 (Perspective Warp) 적용", value=False)
            rotate_degree = st.sidebar.radio("수동 이미지 회전", [0, 90, 180, 270], index=0)

            # ⚙️ [수정] 기본 선택을 '컬러 유지' 모드로 설정하기 위해 index=1 지정
            st.sidebar.markdown("### 🖼️ 출력 모드 설정")
            output_mode = st.sidebar.radio(
                "결과물 형태", 
                ["흑백 문서 (적응형 이진화)", "컬러 유지 (고화질 영상 보정)"],
                index=1
            )

            # 보정 파라미터
            st.sidebar.markdown("### 🎨 보정 파라미터")
            clip_limit = st.sidebar.slider("조명 보정 강도 (CLAHE)", 0.0, 5.0, 2.0, 0.1)
            denoise_h = st.sidebar.slider("노이즈 저감 강도 (Denoising)", 0, 50, 25, 1)
            sharpness = st.sidebar.slider("선명도 강도 (Sharpening)", 0.0, 3.0, 1.0, 0.1)

            # 흑백 모드일 때만 이진화 세부 파라미터 활성화
            if output_mode == "흑백 문서 (적응형 이진화)":
                st.sidebar.markdown("### 📄 배경/글자 분리")
                block_size = st.sidebar.slider("블록 크기 (Block Size)", 3, 99, 31, 2)
                c_value = st.sidebar.slider("임계값 보정 (C Value)", -30, 30, -5, 1)

            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("원본 이미지")
                st.image(image, use_container_width=True)
                
            with col2:
                st.subheader("최종 개선 이미지")

                with st.spinner("이미지 파이프라인 처리 중..."):
                    processed_img = img_array.copy()

                    # 0. 수동 회전 제어 적용
                    if rotate_degree == 90:
                        processed_img = cv2.rotate(processed_img, cv2.ROTATE_90_CLOCKWISE)
                    elif rotate_degree == 180:
                        processed_img = cv2.rotate(processed_img, cv2.ROTATE_180)
                    elif rotate_degree == 270:
                        processed_img = cv2.rotate(processed_img, cv2.ROTATE_90_COUNTERCLOCKWISE)

                    # 1. 원근 변환 및 자동 회전
                    if use_warp:
                        processed_img = apply_perspective_warp(processed_img)

                    # 2. 출력 모드에 따른 파이프라인 분기
                    if output_mode == "컬러 유지 (고화질 영상 보정)":
                        if processed_img.shape[2] == 4:
                            processed_img = cv2.cvtColor(processed_img, cv2.COLOR_RGBA2RGB)
                        
                        # LAB 컬러 공간 변환 후 L(밝기) 채널에만 필터 적용
                        lab = cv2.cvtColor(processed_img, cv2.COLOR_RGB2LAB)
                        l, a, b = cv2.split(lab)

                        if clip_limit > 0:
                            l = apply_clahe(l, clip_limit=clip_limit)
                        if denoise_h > 0:
                            l = apply_denoising(l, h=denoise_h)
                        if sharpness > 0:
                            l = apply_sharpening(l, sharpness)

                        final_lab = cv2.merge([l, a, b])
                        final_img_rgb = cv2.cvtColor(final_lab, cv2.COLOR_LAB2RGB)

                    else:
                        # 흑백 이진화 파이프라인
                        if len(processed_img.shape) == 3:
                            gray_img = cv2.cvtColor(processed_img, cv2.COLOR_RGB2GRAY) if processed_img.shape[2] == 3 else cv2.cvtColor(processed_img, cv2.COLOR_RGBA2GRAY)
                        else:
                            gray_img = processed_img.copy()

                        if clip_limit > 0:
                            gray_img = apply_clahe(gray_img, clip_limit=clip_limit)
                        if denoise_h > 0:
                            gray_img = apply_denoising(gray_img, h=denoise_h)
                        if sharpness > 0:
                            gray_img = apply_sharpening(gray_img, sharpness)
                        
                        gray_img = apply_adaptive_binarization(gray_img, block_size=block_size, C=c_value)
                        final_img_rgb = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)

                st.image(final_img_rgb, use_container_width=True)
                
                # 다운로드 로직
                mime_type = uploaded_file.type
                save_format = mime_type.split('/')[-1].upper()
                if save_format == "JPG":
                    save_format = "JPEG"

                result_pil = Image.fromarray(final_img_rgb)
                buf = io.BytesIO()
                result_pil.save(buf, format=save_format)
                byte_im = buf.getvalue()

                st.download_button(
                    label="개선된 이미지 다운로드", 
                    data=byte_im, 
                    file_name=f"enhanced_{uploaded_file.name}", 
                    mime=mime_type
                )
            
        except Exception as e:
            st.error(f"오류 발생: {e}")

if __name__ == "__main__":
    main()