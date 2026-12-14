import json
from sys import argv
from typing import List, Dict, Any


def check_arguments() -> Dict[str, str]:
    """Validate and process the command-line arguments.

    The function checks that only the supported arguments are used, that
    arguments are not repeated, and that each argument has an associated
    filename.

    Returns:
        A dictionary containing the provided arguments and their filenames.

    Raises:
        ValueError: If there are too many arguments, an invalid argument is
            provided, an argument is repeated, or an argument has no filename.
    """
    if len(argv) > 7:
        raise ValueError("There are more arguments than the allowed")
    if len(argv) == 1:
        return {}
    files_names = dict()
    valid_arguments = {"--functions_definition", "--input", "--output"}
    for i in range(1, len(argv), 2):
        if argv[i] not in valid_arguments:
            raise ValueError(f"{argv[i]} is not a valid argument or is repeat")
        if i + 1 >= len(argv) or argv[i + 1] in valid_arguments:
            raise ValueError(f"{argv[i]} requieres a filename")

        files_names[argv[i]] = argv[i + 1]
        valid_arguments.remove(argv[i])
    return files_names


def check_function_definitions(filename: str =
                               "data/input/functions_definition.json"
                               ) -> Dict[str, Any]:
    """Validate and load the function definitions from a JSON file.

    The function checks the structure and types of the function definitions
    and converts them into a dictionary containing each function's
    description and parameters.

    Args:
        filename: Path to the JSON file containing the function definitions.
            Defaults to the project's standard function definitions file.

    Returns:
        A dictionary containing the validated function definitions.

    Raises:
        ValueError: If the JSON objects contain invalid keys or data types.
    """
    with open(filename, "r") as file:
        fuctions = json.load(file)

    ft_dictionary = dict()
    for f in fuctions:
        extras = set(f.keys()) - {'name', 'description',
                                  'parameters', 'returns'}
        if extras:
            raise ValueError(f"The object has '{extras}' keys "
                             "that is not allowed")

        if not isinstance(f['name'], str):
            raise ValueError("The name must be 'string'")

        if not isinstance(f['description'], str):
            raise ValueError("The description must be 'string'")

        if not isinstance(f['parameters'], dict):
            raise ValueError("The parameters must be 'dictionary'")

        parameters = dict()
        for param, value in f['parameters'].items():
            if not isinstance(value['type'], str):
                raise ValueError("The parameter type must be 'string'")
            parameters.update({param: value['type']})

        if not isinstance(f['returns'], dict):
            raise ValueError("The returns must be 'dictionary'")
        ft_dictionary.update({f['name']: {"description": f['description'],
                                          "parameters": parameters}})
    return ft_dictionary


def check_prompt(filename: str =
                 "data/input/function_calling_tests.json") -> List[str]:
    """Validate and load prompts from a JSON file.

    The function checks that each object contains only the allowed ``prompt``
    field and that its value is a string.

    Args:
        filename: Path to the JSON file containing the prompts.
            Defaults to the project's standard prompt file.

    Returns:
        A list containing the validated prompts.

    Raises:
        ValueError: If a prompt object contains invalid keys or if the prompt
            value is not a string.
    """
    with open(filename, "r") as file:
        prompts_file = json.load(file)

    prompts = []
    for p in prompts_file:
        extras = set(p.keys()) - {'prompt'}
        if extras:
            raise ValueError(f"The object has '{extras}' keys "
                             "that is not allowed")
        if not isinstance(p['prompt'], str):
            raise ValueError("The name must be 'string'")
        prompts.append(p['prompt'])

    return prompts
