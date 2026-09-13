import asyncio
from agent import synthesize_speech

async def test():
    print("Testing XTTS generation...")
    text = "مرحبا بيك في البوابة الرسمية، كيفاش نقدر نعاونك؟"
    out = await synthesize_speech(text)
    print(f"Success! Audio saved to: {out}")

asyncio.run(test())
