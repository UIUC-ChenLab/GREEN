import os, time, argparse, requests, jsonlines
import asyncio
from autogen_core.models import UserMessage
from autogen_ext.models.ollama import OllamaChatCompletionClient
from alpacaeval2dataset import alpacaeval2_instructions

EXPERIMENT_MAX_SECONDS = 300 * 100
LLM_name = "qwen2.5:1.5b-instruct-q8_0"
MAX_NUM_THREADS = 8
RESULT_FILE_PATH = "/root/results.json"
RESTART_SLEEP_SECONDS = 1

def read_jsonlines(filepath):
    data = []
    try:
        with jsonlines.open(filepath, 'r') as reader:
            for obj in reader:
                data.append(obj)
    except:
        pass
    return data

def write_jsonlines(filepath, content):
    with jsonlines.open(filepath, 'w') as f:
        f.write_all(content)

def read_file_local(filepath):
    with open(filepath, 'r') as f:
        return f.read()

def write_file_local(filepath, content):
    with open(filepath, 'w') as f:
        f.write(str(content)+"\n")

def check_ollama_alive(ip_addr, max_retry=3):
    left_retries = max_retry
    while left_retries > 0:
        try:
            resp = requests.get("http://"+ip_addr+":11434/api/tags")
            return resp.status_code == 200
        except:
            left_retries -= 1
    return False

async def main(num_eval_instructions, num_threads, verbose=False):
    # Assuming your Ollama server is running locally on port 11434.
    ollama_model_client = OllamaChatCompletionClient(model=LLM_name, options={"num_thread": num_threads, "temperature": 0.0})
    completed_count = 0
    while completed_count < num_eval_instructions:
        try:
            # read existing results
            all_results = read_jsonlines(RESULT_FILE_PATH)
            if len(all_results) == num_eval_instructions:
                break
            # make sure ollama is alive
            if not check_ollama_alive("localhost"):
                if args.verbose:
                    os.system("ollama serve &")
                else:
                    os.system("ollama serve > /dev/null 2>&1 &")
            assert check_ollama_alive("localhost"), "Ollama is not alive."
            # start running tasks
            eval_i = len(all_results)
            response = await ollama_model_client.create([UserMessage(content=alpacaeval2_instructions[eval_i], source="user")])
            cur_result = {'index': eval_i, "response": response.content}
            all_results.append(cur_result)
            write_jsonlines(filepath=RESULT_FILE_PATH, content=all_results)
            print("PROGRESS:", len(all_results)/num_eval_instructions)
        except Exception as e:
            if verbose:
                print("Exception:", e)
            time.sleep(RESTART_SLEEP_SECONDS)


def parse_args():
    parser = argparse.ArgumentParser(description="Configurations for running Mixture of Agents workload with 2 docker containers.")
    parser.add_argument('--verbose', type=bool, default=False, help="Enable verbose for debug log printing.")
    parser.add_argument('--instructions', type=int, default=81, help="Number of instructions to run, min is 1 and max is 805.")
    parser.add_argument('--num_threads', type=int, default=8, help="Number of CPU threads.")
    return parser.parse_args()


# Run the async function
if __name__ == "__main__":
    args = parse_args()
    num_eval_instructions = args.instructions
    num_eval_instructions = max(1, min([805, args.instructions]))
    start_time = time.time()
    asyncio.run(main(num_eval_instructions=num_eval_instructions, num_threads=args.num_threads, verbose=args.verbose))
    if args.verbose:
        print("################ Total time(s):", time.time() - start_time, "################")