from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse
from PIL import Image, ImageDraw, ImageOps, ImageFont
from io import BytesIO
import google.generativeai as genai
import base64
import json
import re
import os

app = FastAPI()

genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

@app.get("/")
async def home():
    return FileResponse("index.html")


@app.post("/annotate_receipt")
async def annotate_receipt(
    photo: UploadFile = File(...),
    tax_rate: float = Form(...)
):
    
    contents = photo.file.read()
    image = Image.open(BytesIO(contents))

    # fix phone rotation metadata
    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    # use genai
    model = genai.GenerativeModel("gemini-2.5-flash")

    response = model.generate_content([
        """
        Extract subtotal, tax, and total from this receipt.

        Return valid JSON only with this schema:
        {
        "subtotal": number,
        "tax": number,
        "total": number
        }
        """,
        image
    ])

    print(response.text)

    # clean possible ```json ... ``` wrappers
    clean_text = response.text.strip()

    clean_text = re.sub(r"^```json", "", clean_text)
    clean_text = re.sub(r"^```", "", clean_text)
    clean_text = re.sub(r"```$", "", clean_text)
    clean_text = clean_text.strip()

    data = json.loads(clean_text)

    subtotal = data["subtotal"]

    new_total = subtotal * (1 + tax_rate / 100)

    # annotate
    draw = ImageDraw.Draw(image)

    width, height = image.size

    text = f"Tax rate: {tax_rate}%, new total: {new_total}"

    font_size = max(20, int(height * 0.04))
    font = ImageFont.truetype("DejaVuSans.ttf", font_size)

    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    x = (width - text_width) // 2
    y = height - text_height - int(height * 0.02)

    draw.text((x, y), text, fill=(255, 0, 0), font=font)

    # save image into memory
    buffer = BytesIO()
    image.save(buffer, format="PNG")

    # convert to base64
    encoded_image = base64.b64encode(buffer.getvalue()).decode()

    return {
        "amount_before_tax": subtotal,
        "receipt": {
            "mimeType": "image/png",
            "data": encoded_image
        }
    }