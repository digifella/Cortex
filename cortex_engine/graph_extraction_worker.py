# ## File: graph_extraction_worker.py
# Version: 2.1.1 ("Verbose Debugging")
# Date: 2025-07-08
# Purpose: Guided graph extraction using Ollama's native structured output.
#          - FIX (v2.1.1): Added verbose print statements to stderr for debugging
#            the inputs and outputs of the extraction process.

import sys
import argparse
import json
import ollama
from jsonschema.validators import validator_for
from referencing import Registry

from .utils.logging_utils import get_logger

logger = get_logger(__name__)

def main():
    """
    Accepts model name and schema via arguments, reads the prompt from stdin,
    performs guided generation, and prints the resulting JSON to stdout.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", required=True, type=str, help="The name of the Ollama model to use.")
    parser.add_argument("--schema-str", required=True, type=str, help="The Pydantic JSON schema as a string.")
    args = parser.parse_args()

    try:
        schema = json.loads(args.schema_str)
        if not isinstance(schema, dict):
            raise ValueError("JSON schema must be an object.")
        validator_class = validator_for(schema)
        validator_class.check_schema(schema)
        validator = validator_class(schema, registry=Registry())
        prompt = sys.stdin.read()
        client = ollama.Client()

        # --- START: v2.1.1 DEBUGGING ADDITION ---
        # Log all the inputs this worker script received
        logger.debug("--- GRAPH EXTRACTION WORKER (v2.1.1) INPUTS ---")
        logger.debug(f"Model Name: {args.model_name}")
        logger.debug(f"Schema: {args.schema_str}")
        logger.debug(f"Prompt Text (first 500 chars): {prompt[:500]}...")
        logger.debug("-------------------------------------------------")
        # Keep stderr output for debugging compatibility
        print("--- GRAPH EXTRACTION WORKER (v2.1.1) INPUTS ---", file=sys.stderr)
        print(f"Model Name: {args.model_name}", file=sys.stderr)
        print(f"Schema: {args.schema_str}", file=sys.stderr)
        print(f"Prompt Text (first 500 chars): {prompt[:500]}...", file=sys.stderr)
        print("-------------------------------------------------", file=sys.stderr)
        # --- END: v2.1.1 DEBUGGING ADDITION ---

        response = client.generate(model=args.model_name, prompt=prompt, format=schema)
        generated_json_str = response.response
        # Local $defs resolve normally; external schema references are never fetched.
        validator.validate(json.loads(generated_json_str))

        # --- START: v2.1.1 DEBUGGING ADDITION ---
        # Log the raw generated output
        logger.debug("--- RAW LLM EXTRACTION OUTPUT ---")
        logger.debug(generated_json_str)
        logger.debug("---------------------------------")
        # Keep stderr output for debugging compatibility
        print("--- RAW LLM EXTRACTION OUTPUT ---", file=sys.stderr)
        print(generated_json_str, file=sys.stderr)
        print("---------------------------------", file=sys.stderr)
        # --- END: v2.1.1 DEBUGGING ADDITION ---

        print(generated_json_str) # This is the actual output for the parent script
        sys.exit(0)

    except Exception as e:
        logger.error(f"Worker script failed: {e}")
        print(f"Worker script failed: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
