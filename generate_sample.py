from app import generate_image


def main():
    image, path, final_prompt, negative_prompt = generate_image(
        prompt="a quiet futuristic room with warm sunlight, clean architecture, detailed interior, cinematic realism",
        negative_prompt="blurry, low quality, distorted, watermark, text, logo, jpeg artifacts, extra fingers",
        seed=42,
        quality_preset="cinematic_photo",
    )
    print(path)
    print(final_prompt)
    print(negative_prompt)


if __name__ == "__main__":
    main()
