from sys import stderr
from pathlib import Path
import json

from src.check_input import check_arguments
from src.check_input import check_function_definitions
from src.check_input import check_prompt
from src.CALL_ME_MAYBE import CALL_ME_MAYBE
from llm_sdk.__init__ import Small_LLM_Model


if __name__ == "__main__":
    """Run the CALL-ME-MAYBE function-calling process.

    This function reads the command-line arguments, loads the function
    definitions and prompts, performs function selection and parameter
    extraction using the LLM, and saves the results in JSON format.
    """
    try:
        arguments = check_arguments()
        if "--functions_definition" in arguments:
            functions = check_function_definitions(
                arguments["--functions_definition"])
        else:
            functions = check_function_definitions()
        if "--input" in arguments:
            prompts = check_prompt(arguments["--input"])
        else:
            prompts = check_prompt()

        cmm = CALL_ME_MAYBE(functions=functions, llm=Small_LLM_Model())

        json_list = []
        for p in prompts:
            function_name = cmm.constraint_decoding_functions(p)
            parameters = cmm.constraint_decoding_parameters(function_name, p)
            json_object = {"prompt": p,
                           "name": function_name,
                           "parameters": parameters}
            json_list.append(json_object)

        output_default_path = "data/output/function_calling_results.json"
        output_path = Path(arguments.get("--output", output_default_path))
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(json_list, file, indent=4, ensure_ascii=False)
    except ValueError as error:
        stderr.write(f"Error: {error}\n")
    except FileNotFoundError as error:
        stderr.write(f"Error: {error}\n")
    except json.decoder.JSONDecodeError as error:
        stderr.write(f"Error: {error}\n")
    except KeyError as error:
        stderr.write(f"Error: The object's structure must have {error}\n")
    except KeyboardInterrupt as error:
        stderr.write(f"Error: {error}\n")
    except OSError as error:
        stderr.write(f"Error: {error}\n")
