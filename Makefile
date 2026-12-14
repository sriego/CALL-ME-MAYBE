PINK   = \033[38;5;213m
PURPLE = \033[38;5;177m
BLUE   = \033[38;5;39m
GREEN  = \033[38;5;48m
RESET  = \033[0m

PROJECT = src

export UV_CACHE_DIR=/tmp/$USER/.cache/uv
export UV_PROJECT_ENVIRONMENT=/tmp/$USER/.venv
export HF_HOME=/tmp/$USER/.cache/huggingface

all: run

banner:
	@printf "$(PINK)   ___   _   _    _        __  __ ___     __  __   ___   _____ ___ \n"
	@printf "$(PURPLE)  / __| /_\\ | |  | |      |  \\/  | __|   |  \\/  | /_\\\\ \\ / / _ ) __|\n"
	@printf "$(BLUE) | (__ / _ \\| |__| |__    | |\\/| | _|    | |\\/| |/ _ \\\\ V /| _ \\ _| \n"
	@printf "$(GREEN)  \\___/_/ \\_\\____|____|   |_|  |_|___|   |_|  |_/_/ \\_\\_| |___/___|\n\n"
	@printf "$(RESET)"

install: banner
	@printf "$(GREEN)Installing dependencies...$(RESET)\n"
	@uv sync
	@printf "$(GREEN)Environment ready ✔$(RESET)\n"

run: install
	@printf "$(GREEN)Running CALL ME MAYBE...$(RESET)\n"
	@uv run python -m src

debug: install
	@printf "$(YELLOW)Starting debugger...$(RESET)\n"
	@uv run python -m pdb -m src

lint: install
	@printf "$(BLUE)Running flake8...$(RESET)\n"
	@uv run flake8 src
	@printf "$(GREEN)Success: no issues found in any source files ✔$(RESET)\n"

	@printf "$(BLUE)Running mypy...$(RESET)\n"
	@uv run mypy src \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs \
		--follow-imports=skip

	@printf "$(GREEN)Lint finished ✔$(RESET)\n"

clean: banner
	@printf "$(PINK)Cleaning project...$(RESET)\n"
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@rm -rf .mypy_cache
	@rm -rf .venv
	@printf "$(PINK)Project cleaned ✔$(RESET)\n"


.PHONY: banner install run debug lint clean
