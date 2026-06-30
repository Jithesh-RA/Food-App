import os
import base64
import hashlib
import json
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from groq import Groq

# Load environment variables from local .env file
load_dotenv()

# Set up dynamic path mapping for templates inside Vercel serverless environments
current_dir = os.path.dirname(os.path.abspath(__file__))
template_dir = os.path.abspath(os.path.join(current_dir, '..', 'templates'))

app = Flask(__name__, template_folder=template_dir)

# Clean initialization of the Groq Client connection
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

KNOWN_INGREDIENTS_FILE = os.path.join(current_dir, 'known_ingredients.json')

def load_known_ingredients():
    """Reads learned image hashes from storage fallback."""
    if os.path.exists(KNOWN_INGREDIENTS_FILE):
        try:
            with open(KNOWN_INGREDIENTS_FILE, 'r') as f:
                return json.load(f)
        except:
            return {}
    return {}

def save_known_ingredient(img_hash, name):
    """Saves a map link between a unique snapshot hash and an ingredient descriptor text."""
    data = load_known_ingredients()
    data[img_hash] = name
    try:
        with open(KNOWN_INGREDIENTS_FILE, 'w') as f:
            json.dump(data, f)
        return True
    except Exception as e:
        print(f"Error saving learned reference asset: {e}")
        return False

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/train', methods=['POST'])
def train_image_recognition():
    """Learns an ingredient's look by mapping its file signature to an explicit label."""
    image_file = request.files.get('train_image')
    ingredient_name = request.form.get('ingredient_name', '').strip()
    
    if not image_file or not ingredient_name:
        return jsonify({"error": "Provide both a valid training image file and a matching ingredient name."}), 400
        
    try:
        image_bytes = image_file.read()
        img_hash = hashlib.sha256(image_bytes).hexdigest()
        save_known_ingredient(img_hash, ingredient_name)
        return jsonify({"success": True, "registered_as": ingredient_name})
    except Exception as e:
        return jsonify({"error": f"Failed to persist ingredient training data: {str(e)}"}), 500

@app.route('/api/generate-plan', methods=['POST'])
def generate_unified_plan():
    """Unified engine to process targets alongside optional ingredients or image files."""
    if not client:
        return jsonify({"error": "Missing configured GROQ_API_KEY in server configurations."}), 500
        
    persona = request.form.get('persona', 'Dormant/Sedentary')
    cuisine = request.form.get('cuisine', 'Standard American')
    effort = request.form.get('effort', 'Medium (30 mins)')
    text_ingredients = request.form.get('ingredients', '').strip()
    image_file = request.files.get('pantry_image')
    
    # Process potential learning system overrides if an image file is present
    if image_file and image_file.filename != '':
        image_bytes = image_file.read()
        img_hash = hashlib.sha256(image_bytes).hexdigest()
        
        # Check database for exact matching memory keys
        known_dict = load_known_ingredients()
        learned_item = known_dict.get(img_hash, "")
        
        if learned_item:
            if text_ingredients:
                text_ingredients += f", {learned_item}"
            else:
                text_ingredients = learned_item
        
        encoded_image = base64.b64encode(image_bytes).decode('utf-8')
        image_attached = True
    else:
        image_attached = False

    structured_prompt = f"""
    You are NutriCraft AI, an elite sports and medical dietitian. Create a personalized nutritional layout matching:
    Persona Context: {persona}
    Cuisine Style: {cuisine}
    Effort Constraints: {effort}
    User Available Ingredients: {text_ingredients if text_ingredients else 'None provided (Generate a balanced plan based on default items)'}

    CRITICAL INSTRUCTIONS:
    1. If user ingredients are provided, evaluate them item by item inside the "ingredient_analysis" array. Label each item as either "good" or "bad" based on how well it fits the persona objective (e.g., protein sources are good for Hypertrophy; sugary items might be bad for Type 2 Diabetes). State the explicit nutritional reason.
    2. If ingredients are provided, the breakfast, lunch, and dinner suggestions MUST focus on maximizing the items labeled "good".
    3. If no ingredients are provided, leave the "ingredient_analysis" array empty [] and generate a wonderful standard balanced plan.
    4. All meal values in the "menu" block must be flat, clean plain text strings. Do NOT embed objects inside breakfast, lunch, or dinner.

    Format your complete response as a raw JSON string matching this layout precisely:
    {{
       "macros": {{
          "protein": "e.g., 140g",
          "carbs": "e.g., 210g",
          "fats": "e.g., 65g"
       }},
       "ingredient_analysis": [
          {{
             "name": "ingredient name",
             "status": "good" or "bad",
             "reason": "short explanation of alignment with persona/cuisine targets"
          }}
       ],
       "menu": {{
          "breakfast": "A single plain text sentence detailing the meal recipe structure and macro logic.",
          "lunch": "A single plain text sentence detailing the meal recipe structure and macro logic.",
          "dinner": "A single plain text sentence detailing the meal recipe structure and macro logic."
       }},
       "shopping_list": ["missing item 1", "missing item 2"]
    }}
    """
    
    if image_attached:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": structured_prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{encoded_image}"
                        }
                    }
                ]
            }
        ]
        active_model = "llama-3.2-11b-vision-preview"
    else:
        messages = [
            {"role": "user", "content": structured_prompt}
        ]
        active_model = "llama-3.1-8b-instant"

    try:
        completion = client.chat.completions.create(
            model=active_model,
            messages=messages,
            response_format={"type": "json_object"}
        )
        return completion.choices[0].message.content
    except Exception as e:
        return jsonify({"error": f"Unified engine analysis failure: {str(e)}"}), 500

if __name__ == '__main__':
    print("🤖 NutriCraft AI Dev Engine Starting locally...")
    print("🔗 Point your browser to http://127.0.0.1:3000")
    app.run(debug=True, port=3000)