"""
Generate samples from fine-tuned LLaMA model using Modal for serverless execution.

To run this script, ensure you have Modal installed and configured.
Make sure you are in the model_training directory. Then run:
```bash
modal run generate_llama_exp_serverless.py --output-dir="<SFT PATH>" --dataset-name="feedback_qesconv" --start-index=0
```

This should be run after finetune_llama_serverless.py has been executed.
Note the output_dir should point to the SFT output directory containing the final_merged_checkpoint.
This is assumed to be at /root/model_training/models/output if using default settings in finetune_llama_serverless.py.
Sorry output is poorly named here, since its the (SFT) output directory, but other models may be used for generation.

Also, assumes the `test.json` dataset is available locally at model_training/data/feedback_qesconv/. This test set does not have a reference response, just the prompt.
This is DIFFERENT from the dataset used for training (`feedback_qesconv_labeledsplit`), which has both prompt and reference response for `train.json` and `valid.json`.
"""

# modal run generate_llama_exp_serverless.py --output-dir="/root/model_training/models/output" --dataset-name="feedback_qesconv_reformatted" --start-index=0

import modal
import os
from dataclasses import dataclass, field
from typing import Optional
import json
from huggingface_hub import login
login(token = os.environ.get("huggingface_api_key"))

app = modal.App("generate-multilevelfeedback-llama")

# Define persistent modal volume for trained models
MODEL_VOLUME = modal.Volume.from_name("trained-llama-models", create_if_missing=True)

# Define dependencies
image = (
    modal.Image.debian_slim()
    .pip_install(
        "torch",
        "transformers",
        "accelerate",
        "peft",
        "datasets",
        "trl",
        "bitsandbytes",
        "python-dotenv",
        "numpy",
        "scipy",
        "tqdm",
        "jsonschema",
    )
    .add_local_dir(".", remote_path="/root/model_training", ignore=["venv", "__pycache__", "*.git*"])
)

@dataclass
class ScriptArguments:
    model_name: Optional[str] = field(default="meta-llama/Meta-Llama-3.1-8B-Instruct", metadata={"help": "the model name"})
    packing: Optional[bool] = field(default=True, metadata={"help": "whether to use packing for SFTTrainer"})
    start_index: Optional[int] = field(default=0, metadata={"help": "start index"})
    dataset_name: Optional[str] = field(default="feedback_qesconv_reformatted", metadata={"help": "dataset name"})
    threshold: Optional[float] = field(default=0.5, metadata={"help": "threshold"})
    output_dir: Optional[str] = field(default="/root/model_training/models/output_research", metadata={"help": "output directory where the model checkpoint is located and where experiment generations will be saved"})

MAX_TRIES = 2  # Reduced from 5 to 2 for faster generation

@app.function(
    image=image,
    gpu="H100",
    timeout=86400,  # 24 hours
    volumes={"/root/model_training/models": MODEL_VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")]
)
def generate_samples(
    output_dir: str = "/root/model_training/models/output_research",
    dataset_name: str = "feedback_qesconv_reformatted",
    start_index: int = 0,
    threshold: float = 0.8,  # Higher threshold = fewer improvement generations
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
    from torch.nn.functional import softmax
    from datasets import load_dataset
    from tqdm import tqdm
    from transformers import set_seed
    from jsonschema import validate as jsonschema_validate, ValidationError as JsonSchemaValidationError

    # Set seed for reproducibility
    set_seed(42)
    torch.manual_seed(42)

    # Get HF token from Modal secret
    access_token = os.environ.get("huggingface_api_key")

    # Set environment variables
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    def ann_check(ann):
        if "goodareas" not in ann:
            raise Exception("No goodareas in annotation!")
        if "perfect" not in ann:
            raise Exception("No perfect in annotation!")
        if ann["perfect"] == False:
            if "feedback" not in ann:
                raise Exception("No feedback in annotation!")
            if "badareas" not in ann:
                raise Exception("No areas in annotation!")
            if "alternative" not in ann:
                raise Exception("No alternative in annotation!")


    class StopOnTokens(StoppingCriteria):
        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
            stop_ids = [29913, 12258, 500, 2]
            for stop_id in stop_ids:
                if input_ids[0][-1] == stop_id:
                    return True
            return False

    def extract_output(s):
        start_index = s.find("Response:")
        start_index += len("Response:")
        extracted_string = s[start_index:].strip()
        return extracted_string.rstrip('</s>') 
    
    
    def extract_json_from_text(text):
        """Extract the first valid JSON object from text, handling extra data."""
        import json
        import re
        
        # First try to find JSON starting with {
        json_start = text.find('{')
        if json_start == -1:
            return text.strip()
        
        # Extract from the first { to the end
        potential_json = text[json_start:].strip()
        
        # Try to parse the entire string first
        try:
            json.loads(potential_json)
            return potential_json
        except json.JSONDecodeError:
            pass
        
        # If that fails, try to find the end of the first JSON object
        brace_count = 0
        end_pos = -1
        
        for i, char in enumerate(potential_json):
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0:
                    end_pos = i + 1
                    break
        
        if end_pos > 0:
            first_json = potential_json[:end_pos]
            try:
                json.loads(first_json)
                return first_json
            except json.JSONDecodeError:
                pass
        
        return potential_json

    def sanitize_annotation(ann: dict) -> dict:
        """Keep only expected keys to match README output format."""
        allowed_keys = {"perfect", "goodareas", "feedback", "badareas", "alternative"}
        sanitized = {k: v for k, v in ann.items() if k in allowed_keys}
        return sanitized

    # JSON Schema and instruction block to constrain model output
    JSON_SCHEMA = {
        "type": "object",
        "additionalProperties": False,
        "required": ["perfect", "goodareas", "feedback", "badareas", "alternative"],
        "properties": {
            "perfect": {"type": "boolean"},
            "goodareas": {
                "type": "array", 
                "items": {"type": "string"},
                "description": "Areas where helper excelled. Choose from: Reflections, Questions, Suggestions, Validation, Self-disclosure, Empathy, Professionalism, Structure"
            },
            "feedback": {"type": "string"},
            "badareas": {
                "type": "array", 
                "items": {"type": "string"},
                "description": "Areas needing improvement. Choose from: Reflections, Questions, Suggestions, Validation, Self-disclosure, Empathy, Professionalism, Structure"
            },
            "alternative": {"type": "string"}
        }
    }

    def validate_annotation_schema(obj: dict):
        jsonschema_validate(instance=obj, schema=JSON_SCHEMA)

    SCHEMA_INSTRUCTION = (
        "You must return a single JSON object that conforms to the following JSON Schema. "
        "No extra keys are allowed (additionalProperties=false). Do not include explanations or text outside the JSON.\n\n"
        f"Schema: {JSON_SCHEMA}\n\n"
        "For goodareas and badareas, choose from these specific categories: "
        "Reflections, Questions, Suggestions, Validation, Self-disclosure, Empathy, Professionalism, Structure\n\n"
        "Return only JSON. No markdown, no code fences, no trailing text.\n\n"
    )

    # Few-shot example to steer schema and style
    FEW_SHOT_EXAMPLE = (
        "### Input:\n"
        "Seeker: I'm okay i guess. How are you?\n"
        "Helper: I'm pretty good, I can't complain. Is there any thing going on with your life that you would like to discuss?\n"
        "Seeker: My marriage recently fell apart and i had to relocate to NC with my children. That's going as well as you would think it is.\n"
        "Helper: I know separation isn't easy, especially with children involved. How are you coping with this transition?\n"
        "Seeker: I guess im okay, a little shaky and still find myself in tears from time to time. Honestly it is nothing new for me. I've suffered from depressions since i was a young teen\n"
        "Helper: Well breakup is not easy so what you're feeling is normal. Have you ever sought out professional help for depression?\n"
        "Seeker: Yes I go to the local mental health. I'm actually bipolar 1 which kinda makes my depression a little worse. I see a counselor twice a month. I still however have some trouble in between visits. I just can not afford to be seen more often.\n"
        "Helper: Are there hobbies or activities that you do that help you cope with issues such as jogging, reading, etc.?\n\n"
        "### Response:\n"
        "{\"perfect\": false, \"goodareas\": [], \"feedback\": \"The goal is to provide emotional support and help the seeker feel understood. It would be better to empathize with the seeker's situation before suggesting a coping strategy.\", \"badareas\": [\"Empathy\", \"Suggestions\"], \"alternative\": \"It sounds like you're really trying to manage your depression and it's not easy. It's great that you're seeing a counselor regularly. Can you tell me more about the strategies you're currently using to cope?\"}\n\n"
    )

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B-Instruct", token=access_token)

    print(f"Loading dataset: {dataset_name}")
    try:
        dataset = load_dataset(f"/root/model_training/data/{dataset_name}")
        print(f"Successfully loaded dataset: {dataset_name}")
    except Exception as e:
        print(f"FAILED TO LOAD DATASET: {e}")
        return None

    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = 'left'

    dataset['test'] = dataset['test'].map(lambda x: {'text': f'<s>{x["text"]}',
                                                     'helper_index': x['helper_index'],
                                                     'conv_index': x['conv_index']})

    # Determine model path
    dpo = ""
    if 'dpo' in output_dir:
        dpo = "_dpo"
    output_merged_dir = os.path.join(output_dir, f"final_merged_checkpoint{dpo}")

    print(f"Loading model from: {output_merged_dir}")
    model = AutoModelForCausalLM.from_pretrained(
        output_merged_dir,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )
    model.eval()

    print(f"Starting generation from index {start_index} to {len(dataset['test'])}")

    with torch.no_grad():
        generations = []
        for ind in tqdm(range(start_index, len(dataset['test']))):
            outputs = []
            true_count = 0
            for _ in range(2):  # reduced samples for faster generation
                helper_line = dataset['test'][ind]['text'].split('Response:')[0].split('\n')[-3]

                # Use just the test prompt with schema instruction
                original_feedback = SCHEMA_INSTRUCTION + dataset['test'][ind]['text']

                # Generate initial response
                query = tokenizer(original_feedback, add_special_tokens=False, return_tensors="pt").to(model.device)
                output = model.generate(**query, max_new_tokens=200, do_sample=True, temperature=0.7,
                                        eos_token_id=tokenizer.eos_token_id,
                                        pad_token_id=tokenizer.pad_token_id,
                                        stopping_criteria=StoppingCriteriaList([StopOnTokens()]),
                                        top_p=0.9, repetition_penalty=1.1)

                decoded_output = tokenizer.decode(output[0], skip_special_tokens=True)
                feedback_only = extract_output(decoded_output)

                print("----- feedback only: ", feedback_only)

                attempt = 0
                while attempt < MAX_TRIES:
                    try:
                        # Attempt to coerce to first valid JSON substring if extra text exists
                        json_text = extract_json_from_text(feedback_only)
                        loaded = json.loads(json_text)
                        print("------- loaded feedback: ", loaded)
                        # Validate schema; if invalid, trigger retry
                        validate_annotation_schema(loaded)
                        ann_check(loaded)

                        # SELF-SCORING: Model evaluates its own output quality
                        # Create prompt for self-evaluation
                        self_score_prompt = original_feedback + feedback_only + "\n\nIs this feedback perfect? Answer true or false:"
                        self_score_query = tokenizer(self_score_prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
                        
                        # Get model's self-evaluation (single forward pass)
                        with torch.no_grad():
                            self_score_output = model(**self_score_query)
                            logits = self_score_output.logits
                            last_token_logits = logits[0, -1, :]
                            probabilities = softmax(last_token_logits, dim=0)
                            
                            # Get probability of 'true' token
                            true_token_id = tokenizer.convert_tokens_to_ids('true')
                            if true_token_id != tokenizer.unk_token_id and true_token_id < len(probabilities):
                                self_score_prob = probabilities[true_token_id].item()
                            else:
                                self_score_prob = 0.0
                        
                        print(f"Self-score probability: {self_score_prob}")
                        
                        # Use self-scoring instead of generated 'perfect' field
                        is_perfect = self_score_prob > threshold
                        
                        if is_perfect:
                            true_count += 1
                            # Perfect response - use as chosen with score
                            chosen_response = sanitize_annotation(loaded)
                            chosen_response["self_score"] = self_score_prob
                            outputs.append(chosen_response)
                        else:
                            # Not perfect - generate improved version for preference pair
                            splitted = dataset['test'][ind]['text'].split('Response:')[0].split('\n')
                            splitted = splitted[:-2]
                            splitted[-1] = f'Helper: {loaded["alternative"]}'
                            new_prompt = SCHEMA_INSTRUCTION + '\n'.join(splitted) + '\n\n### Response:'
                            
                            # Generate improved response
                            new_prompt_encoded = tokenizer(new_prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
                            improved_output = model.generate(**new_prompt_encoded, max_new_tokens=200, do_sample=True, temperature=0.7,
                                                            eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                                                            stopping_criteria=StoppingCriteriaList([StopOnTokens()]),
                                                            top_p=0.9, repetition_penalty=1.1)
                            decoded_improved_output = tokenizer.decode(improved_output[0])

                            try:
                                improved_feedback_only = extract_output(decoded_improved_output)
                                improved_json_text = extract_json_from_text(improved_feedback_only)
                                new_loaded = json.loads(improved_json_text)
                                validate_annotation_schema(new_loaded)
                                ann_check(new_loaded)
                                
                                # Self-score the improved response
                                improved_score_prompt = new_prompt + improved_feedback_only + "\n\nIs this feedback perfect? Answer true or false:"
                                improved_score_query = tokenizer(improved_score_prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
                                
                                with torch.no_grad():
                                    improved_score_output = model(**improved_score_query)
                                    improved_logits = improved_score_output.logits
                                    improved_last_token_logits = improved_logits[0, -1, :]
                                    improved_probabilities = softmax(improved_last_token_logits, dim=0)
                                    
                                    true_token_id = tokenizer.convert_tokens_to_ids('true')
                                    if true_token_id != tokenizer.unk_token_id and true_token_id < len(improved_probabilities):
                                        improved_score_prob = improved_probabilities[true_token_id].item()
                                    else:
                                        improved_score_prob = 0.0
                                
                                print(f"Improved self-score probability: {improved_score_prob}")
                                
                                # Create preference pair with scores: improved (chosen) vs original (rejected)
                                chosen_response = sanitize_annotation(new_loaded)
                                chosen_response["self_score"] = improved_score_prob
                                
                                rejected_response = sanitize_annotation(loaded)
                                rejected_response["self_score"] = self_score_prob
                                
                                preference_pair = {
                                    "chosen": chosen_response,
                                    "rejected": rejected_response,
                                    "prompt": dataset['test'][ind]['text'],
                                    "original_score": self_score_prob,
                                    "improved_score": improved_score_prob,
                                    "score_improvement": improved_score_prob - self_score_prob
                                }
                                outputs.append(preference_pair)
                                
                            except Exception as e:
                                print(f"Failed to generate improved version: {e}")
                                # Fallback to original if improvement fails
                        outputs.append(sanitize_annotation(loaded))
                        
                        break

                    except (Exception, JsonSchemaValidationError) as e:
                        print(f"### Attempt {attempt + 1} Failed to parse output as json")
                        print(f"Error: {e}")
                        print(f"Raw feedback: {feedback_only[:200]}...")
                        print(f"Extracted JSON: {json_text[:200] if 'json_text' in locals() else 'N/A'}...")
                        print(f"Full decoded output: {decoded_output[:500]}...")
                        print("---\n")
                        attempt += 1

            generations.append({
                "prompt": dataset['test'][ind]['text'],
                "helper_index": dataset['test'][ind]["helper_index"],
                "conv_index": dataset['test'][ind]["conv_index"],
                "output": outputs,
                "percent": true_count/len(outputs) if len(outputs) > 0 else 0.0
            })

            model_name = output_dir.split('/')[-1]

            # Save results every 5 prompts for better progress tracking
            if (ind - start_index + 1) % 5 == 0:
                exp_dir = "/root/model_training/models/exp_research"
                os.makedirs(exp_dir, exist_ok=True)
                output_file = f'{exp_dir}/{dataset_name}_{model_name}_generations_{start_index}.json'
                with open(output_file, "w") as outfile:
                    json.dump(generations, outfile)
                print(f"Saved {len(generations)} generations to: {output_file}")

    # Final save
    exp_dir = "/root/model_training/models/exp_research"
    os.makedirs(exp_dir, exist_ok=True)
    output_file = f'{exp_dir}/{dataset_name}_{model_name}_generations_{start_index}.json'
    with open(output_file, "w") as outfile:
        json.dump(generations, outfile)

    print(f"GENERATION COMPLETE - Saved {len(generations)} generations to: {output_file}")
    return output_file

@app.local_entrypoint()
def main(
    output_dir: str = "/root/model_training/models/output_research",     # default SFT output directory
    dataset_name: str = "feedback_qesconv_reformatted",
    start_index: int = 0,
    threshold: float = 0.8,
):
    print(f"Starting LLaMA generation with output_dir: {output_dir}")
    print(f"Dataset: {dataset_name}")
    print(f"Start index: {start_index}")
    print(f"Threshold: {threshold}")

    # Run the generation
    result_file = generate_samples.remote(
        output_dir=output_dir,
        dataset_name=dataset_name,
        start_index=start_index,
        threshold=threshold,
    )

    if result_file:
        print(f"Generation completed successfully!")
        print(f"Results saved to: {result_file}")
    else:
        print("Generation failed!")
