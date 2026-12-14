from pydantic import BaseModel, Field, ConfigDict
from llm_sdk.__init__ import Small_LLM_Model
from typing import List, Dict, Any, Set


class CALL_ME_MAYBE(BaseModel):
    """Perform constrained function and parameter decoding using an LLM.

    The class stores the available function definitions and the language
    model used to select functions and extract their parameters from prompts.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    functions: Dict[str, Any] = Field(..., min_length=1)
    llm: Small_LLM_Model

    def get_ft_context(self) -> str:
        """Build the context used for function selection.

        Returns:
            A string containing the available function names and descriptions.
        """
        ft_context = "Choose the function that best matches the prompt.\n"
        ft_context += "Available functions:\n"
        for name, values in self.functions.items():
            ft_context += f"-{name}: {values['description']}\n"
        return ft_context

    def get_param_context(self, prompt: str, function: str) -> str:
        """Build the context used for parameter extraction.

        Args:
            prompt: User prompt containing the parameter values.
            function: Name of the function whose parameters are extracted.

        Returns:
            A string containing the prompt and function information.
        """
        param_context = "You are a parameter extractor.\n"
        param_context += "Your task is to find the parameters "
        param_context += "that is on the following prompt. "
        param_context += "Don't execute the function. "
        param_context += "Just return the parameter value."
        param_context += f"Prompt: {prompt}\n"
        param_context += f"Function: {function}\n"
        param_context += "Function description: "
        param_context += f"{self.functions[function]['description']}"
        return param_context

    def get_numeric_context(self, parameter: str) -> str:
        """Build the context used for numeric parameter extraction.

        Args:
            parameter: Name of the numeric parameter.

        Returns:
            A string containing the numeric parameter extraction context.
        """
        context = "\nThe parameter is numeric use # to finish the number.\n"
        context += f"Numeric Parameter to find: {parameter} = "
        return context

    def get_string_context(self, parameter: str) -> str:
        """Build the context used for string parameter extraction.

        Args:
            parameter: Name of the string parameter.

        Returns:
            A string containing the string parameter extraction context.
        """
        context = "\nFind the value of the following string parameter.\n"
        context += f"Parameter: {parameter}\nValue = "
        return context

    def constraint_decoding_functions(self, prompt: str) -> Any:
        """Select the function that best matches a given prompt.

        The function name is generated using constrained decoding, allowing
        only tokens that can form one of the available function names.

        Args:
            prompt: User prompt used to select a function.

        Returns:
            The name of the selected function.

        Raises:
            ValueError: If no valid function name can be generated.
        """
        context = f"{self.get_ft_context()}Prompt: {prompt}\nFunction name:"
        input_ids = self.llm.encode(context).tolist()[0]
        functions_tokens = [self.llm.encode(f).tolist()[0]
                            for f in self.functions.keys()]

        correct_ids: List[int] = []
        while correct_ids not in functions_tokens:
            valid_ids = {f[len(correct_ids)] for f in functions_tokens
                         if f[:len(correct_ids)] == correct_ids}
            if not valid_ids:
                raise ValueError("The name of the funcition is not valid")
            logits = self.llm.get_logits_from_input_ids(input_ids)
            self.masking(logits, valid_ids)
            selected_id = logits.index(max(logits))
            correct_ids.append(selected_id)
            input_ids.append(selected_id)

        return self.llm.decode(correct_ids)

    def masking(self, logits: List[float], valid_ids: Set[int]) -> None:
        """Restrict the logits to a set of valid token IDs.

        Args:
            logits: List of token logits produced by the language model.
            valid_ids: Token IDs allowed by the current constraint.
        """
        for i in range(len(logits)):
            if i not in valid_ids:
                logits[i] = float("-inf")

    def constraint_decoding_parameters(self, function: str,
                                       prompt: str) -> Dict[str, Any]:
        """Extract all parameters required by a function.

        The parameter type defined in the function schema determines which
        constrained decoding method is used.

        Args:
            function: Name of the function whose parameters are extracted.
            prompt: User prompt containing the parameter values.

        Returns:
            A dictionary containing the extracted parameter values.

        Raises:
            ValueError: If a parameter type is not supported.
        """
        parameters = dict()
        context = self.get_param_context(prompt, function)
        input_ids = self.llm.encode(context).tolist()[0]
        ft_parameters = self.functions[function]['parameters']
        for param, param_type in ft_parameters.items():
            if param_type == "number":
                numeric_context = self.get_numeric_context(param)
                input_ids += self.llm.encode(numeric_context).tolist()[0]
                value = self.constraint_decoding_numeric(input_ids, prompt)
            elif param_type == "integer":
                integer_context = self.get_numeric_context(param)
                input_ids += self.llm.encode(integer_context).tolist()[0]
                value = self.constraint_decoding_integer(input_ids)
            elif param_type == "string":
                string_context = self.get_string_context(param)
                string_ids = self.llm.encode(string_context).tolist()[0]
                current_input_ids = input_ids + string_ids
                value = self.constraint_decoding_string(current_input_ids,
                                                        prompt)
                prompt = prompt.replace(value, "", 1)
            else:
                raise ValueError("The type of the parameter is not valid")
            parameters.update({param: value})
        return parameters

    def constraint_decoding_numeric(self, input_ids: List[int],
                                    prompt: str) -> float | None:
        """Extract a decimal numeric value using constrained decoding.

        Args:
            input_ids: Token IDs representing the current model context.
            prompt: Original user prompt, used to determine decimal values.

        Returns:
            The extracted numeric value, or None if no value is generated.
        """
        numeric_tokens = {i: self.llm.encode(i).tolist()[0][0]
                          for i in "0123456789.-#"}
        valid_ids = {numeric_tokens[str(t)] for t in range(10)}
        valid_ids.add(numeric_tokens["-"])
        correct_ids = []
        value = None
        selected_value = ""
        while "#" not in selected_value:
            try:
                value = float(selected_value)
                is_valid = True
            except ValueError:
                is_valid = False

            if selected_value != "" and numeric_tokens["-"] in valid_ids:
                valid_ids.remove(numeric_tokens["-"])
            if is_valid:
                valid_ids.add(numeric_tokens["#"])
            if "." not in selected_value and "." in prompt:
                valid_ids.add(numeric_tokens["."])
            elif numeric_tokens["."] in valid_ids:
                valid_ids.remove(numeric_tokens["."])
            if selected_value.endswith("#"):
                return float(selected_value[:-1])
            if "." in selected_value:
                decimal_part = selected_value.split(".")[1]

                if decimal_part:
                    valid_ids = {numeric_tokens["#"]}
            logits = self.llm.get_logits_from_input_ids(input_ids)
            self.masking(logits, valid_ids)
            selected_id = logits.index(max(logits))
            correct_ids.append(selected_id)
            selected_value = self.llm.decode(correct_ids)
            input_ids.append(selected_id)
        return value

    def constraint_decoding_integer(self, input_ids: List[int]) -> int | None:
        """Extract an integer value using constrained decoding.

        Args:
            input_ids: Token IDs representing the current model context.

        Returns:
            The extracted integer value, or None if no value is generated.
        """
        numeric_tokens = {i: self.llm.encode(i).tolist()[0][0]
                          for i in "0123456789-#"}
        valid_ids = {numeric_tokens[str(t)] for t in range(10)}
        valid_ids.add(numeric_tokens["-"])
        correct_ids = []
        value = None
        selected_value = ""
        while "#" not in selected_value:
            try:
                value = int(selected_value)
                is_valid = True
            except ValueError:
                is_valid = False

            if selected_value != "" and numeric_tokens["-"] in valid_ids:
                valid_ids.remove(numeric_tokens["-"])
            if is_valid:
                valid_ids.add(numeric_tokens["#"])
            if selected_value.endswith("#"):
                return int(selected_value[:-1])

            logits = self.llm.get_logits_from_input_ids(input_ids)
            self.masking(logits, valid_ids)
            selected_id = logits.index(max(logits))
            correct_ids.append(selected_id)
            selected_value = self.llm.decode(correct_ids)
            input_ids.append(selected_id)
        return value

    def constraint_decoding_string(self, input_ids: List[int],
                                   prompt: str) -> Any:
        """Extract a string parameter using constrained decoding.

        The generated tokens are restricted to candidates obtained from
        the original prompt.

        Args:
            input_ids: Token IDs representing the current model context.
            prompt: Original user prompt containing possible string values.

        Returns:
            The extracted string value.

        Raises:
            ValueError: If no valid string candidate can be generated.
        """
        prompt_tokens = self.get_candidates(prompt)

        correct_ids: List[int] = []
        while correct_ids not in prompt_tokens:
            valid_ids = {f[len(correct_ids)] for f in prompt_tokens
                         if (f[:len(correct_ids)] == correct_ids
                             and len(f) > len(correct_ids))}
            if not valid_ids:
                raise ValueError("The name of the funcition is not valid")
            logits = self.llm.get_logits_from_input_ids(input_ids)
            self.masking(logits, valid_ids)
            selected_id = logits.index(max(logits))
            correct_ids.append(selected_id)
            input_ids.append(selected_id)

        return self.llm.decode(correct_ids)

    def get_candidates(self, prompt: str) -> List[List[int]]:
        """Extract possible string candidates from a prompt.

        Quoted text is considered first. If no quoted candidates are found,
        the prompt is split into individual words and punctuation is removed.

        Args:
            prompt: User prompt from which string candidates are extracted.

        Returns:
            A list of token ID sequences representing possible candidates.
        """
        candidates = []

        parts = prompt.split("'")
        if len(parts) % 2 == 1:
            for i in range(1, len(parts), 2):
                candidate = parts[i].strip()
                if candidate:
                    tokens = self.llm.encode(candidate).tolist()[0]
                    candidates.append(tokens)

        parts = prompt.split('"')
        for i in range(1, len(parts), 2):
            candidate = parts[i].strip()
            if candidate:
                tokens = self.llm.encode(candidate).tolist()[0]
                candidates.append(tokens)

        if candidates:
            return candidates

        parts = prompt.split()
        for candidate in parts:
            candidate = candidate.strip(".,!?;:()[]{}")
            if candidate:
                candidates.append(self.llm.encode(candidate).tolist()[0])
        return candidates
