import time, socket, os, jsonlines, argparse, requests, math
import asyncio
from dataclasses import dataclass
from typing import List
from alpacaeval2dataset import alpacaeval2_instructions
from autogen_core import AgentId, MessageContext, RoutedAgent, SingleThreadedAgentRuntime, message_handler
from autogen_core.models import ChatCompletionClient, SystemMessage, UserMessage
from autogen_ext.models.ollama import OllamaChatCompletionClient


EXPERIMENT_MAX_SECONDS = 300 * 100
LLM1 = "qwen2.5:1.5b-instruct-q8_0"
LLM2 = "llama3.2:1b-instruct-q8_0"
AGG_LLM = LLM1
MOA_NUM_LAYERS = 3
RESULT_FILE_PATH = "/root/results.json"
PROGRESS_FILE_PATH = "/root/progress.txt"
RESTART_SLEEP_SECONDS = 1
HTTP_FILE_SERVER_PORT = 8000

# REFERENCE: https://microsoft.github.io/autogen/stable//user-guide/core-user-guide/design-patterns/mixture-of-agents.html

@dataclass
class WorkerTask:
    task: str
    previous_results: List[str]

@dataclass
class WorkerTaskResult:
    result: str

@dataclass
class UserTask:
    task: str

@dataclass
class FinalResult:
    result: str


class WorkerAgent(RoutedAgent):
    def __init__(
        self,
        model_client: ChatCompletionClient,
    ) -> None:
        super().__init__(description="Worker Agent")
        self._model_client = model_client

    @message_handler
    async def handle_task(self, message: WorkerTask, ctx: MessageContext) -> WorkerTaskResult:
        if message.previous_results:
            # If previous results are provided, we need to synthesize them to create a single prompt.
            system_prompt = "You have been provided with a set of responses from various open-source models to the latest user query. Your task is to synthesize these responses into a single, high-quality response. It is crucial to critically evaluate the information provided in these responses, recognizing that some of it may be biased or incorrect. Your response should not simply replicate the given answers but should offer a refined, accurate, and comprehensive reply to the instruction. Ensure your response is well-structured, coherent, and adheres to the highest standards of accuracy and reliability.\n\nResponses from models:"
            system_prompt += "\n" + "\n\n".join([f"{i+1}. {r}" for i, r in enumerate(message.previous_results)])
            model_result = await self._model_client.create(
                [SystemMessage(content=system_prompt), UserMessage(content=message.task, source="user")]
            )
        else:
            # If no previous results are provided, we can simply pass the user query to the model.
            model_result = await self._model_client.create([UserMessage(content=message.task, source="user")])
        assert isinstance(model_result.content, str)
        # print(f"{'-'*80}\nWorker-{self.id} DONE")
        return WorkerTaskResult(result=model_result.content)

class OrchestratorAgent(RoutedAgent):
    def __init__(
        self,
        model_client: ChatCompletionClient,
        worker_agent_types: List[str],
        num_layers: int,
    ) -> None:
        super().__init__(description="Aggregator Agent")
        self._model_client = model_client
        self._worker_agent_types = worker_agent_types
        self._num_layers = num_layers

    @message_handler
    async def handle_task(self, message: UserTask, ctx: MessageContext) -> FinalResult:
        # Create task for the first layer.
        worker_task = WorkerTask(task=message.task, previous_results=[])
        # Iterate over layers.
        for i in range(self._num_layers - 1):
            # Assign workers for this layer.
            worker_ids = [
                AgentId(worker_type, f"{self.id.key}/layer_{i}/worker_{j}")
                for j, worker_type in enumerate(self._worker_agent_types)
            ]
            # Dispatch tasks to workers.
            results = await asyncio.gather(*[self.send_message(worker_task, worker_id) for worker_id in worker_ids])
            # Prepare task for the next layer.
            worker_task = WorkerTask(task=message.task, previous_results=[r.result for r in results])
        # Perform final aggregation.
        system_prompt = "You have been provided with a set of responses from various open-source models to the latest user query. Your task is to synthesize these responses into a single, high-quality response. It is crucial to critically evaluate the information provided in these responses, recognizing that some of it may be biased or incorrect. Your response should not simply replicate the given answers but should offer a refined, accurate, and comprehensive reply to the instruction. Ensure your response is well-structured, coherent, and adheres to the highest standards of accuracy and reliability.\n\nResponses from models:"
        system_prompt += "\n" + "\n\n".join([f"{i+1}. {r}" for i, r in enumerate(worker_task.previous_results)])
        model_result = await self._model_client.create(
            [SystemMessage(content=system_prompt), UserMessage(content=message.task, source="user")]
        )
        assert isinstance(model_result.content, str)
        return FinalResult(result=model_result.content)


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

def write_file_remote(filename, ip_addr, max_retry=5, timeout_seconds=5):
    # due to some limitations, this does not accept a full filepath, but only takes the file basename.
    ret_code = 1
    left_retries = max_retry
    while ret_code != 0 and left_retries > 0:
        ret_code = os.system(" ".join([
            "curl -X PUT --connect-timeout " + str(timeout_seconds), 
            " --upload-file " + filename + " http://"+ip_addr + ":" + str(HTTP_FILE_SERVER_PORT), 
            "> /dev/null 2>&1"]))
        left_retries -= 1
    return ret_code == 0

def read_file_remote(filename, ip_addr, max_retry=5):
    left_retries = max_retry
    while left_retries > 0:
        try:
            resp = requests.get("http://"+ip_addr+":"+str(HTTP_FILE_SERVER_PORT)+"/"+filename)
            if resp.status_code == 200:
                return resp.text
        except:
            left_retries -= 1
    return None

def write_remote_progress(filepath, ip_addr, timeout_seconds=5):
    left_retries = int(math.ceil(EXPERIMENT_MAX_SECONDS / timeout_seconds))
    write_done = False
    local_content = read_file_local(filepath).strip()
    filename = os.path.basename(filepath)
    while not write_done and left_retries > 0:
        write_ret_0 = write_file_remote(filename=filename, ip_addr=ip_addr, max_retry=5, timeout_seconds=timeout_seconds)
        if write_ret_0:
            remote_content = read_file_remote(filename=filename, ip_addr=ip_addr, max_retry=5)
            if remote_content != None and remote_content.strip() == local_content:
                write_done = True
        left_retries -= 1
        if not write_done:
            time.sleep(timeout_seconds)
    return write_done

def check_ollama_alive(ip_addr, max_retry=3):
    left_retries = max_retry
    while left_retries > 0:
        try:
            resp = requests.get("http://"+ip_addr+":11434/api/tags")
            return resp.status_code == 200
        except:
            left_retries -= 1
    return False

def check_http_fileserver_alive(ip_addr, max_retry=3):
    left_retries = max_retry
    while left_retries > 0:
        try:
            resp = requests.get("http://"+ip_addr+":"+str(HTTP_FILE_SERVER_PORT)+"/")
            return resp.status_code == 200
        except:
            left_retries -= 1
    return False


async def main(ip_addr_1, ip_addr_2, num_eval_instructions, num_threads_1, num_threads_2, verbose=False):
    completed_count = 0
    while completed_count < num_eval_instructions:
        try:
            # read existing results
            all_results = read_jsonlines(RESULT_FILE_PATH)
            if len(all_results) == num_eval_instructions:
                print("PROGRESS:", len(all_results)/num_eval_instructions)
                break
            # check ollama alive
            # assert check_ollama_alive(ip_addr_1), "Ollama on IP: "+(ip_addr_1)+" is not alive.
            assert check_ollama_alive(ip_addr_2), "Ollama on IP: "+(ip_addr_2)+" is not alive."
            # create runtime
            eval_i = len(all_results)
            task = alpacaeval2_instructions[eval_i]
            runtime = SingleThreadedAgentRuntime()
            await WorkerAgent.register(
                runtime, "worker1",
                lambda: WorkerAgent(model_client=OllamaChatCompletionClient(model=LLM1, host=ip_addr_1, options={"num_thread": num_threads_1, "temperature": 0.0}))
            )
            await WorkerAgent.register(
                runtime, "worker2",
                lambda: WorkerAgent(model_client=OllamaChatCompletionClient(model=LLM2, host=ip_addr_2, options={"num_thread": num_threads_2, "temperature": 0.0}))
            )
            await OrchestratorAgent.register(
                runtime, "orchestrator",
                lambda: OrchestratorAgent(
                    model_client=OllamaChatCompletionClient(model=AGG_LLM, host=ip_addr_1, options={"num_thread": num_threads_1, "temperature": 0.0}),
                    worker_agent_types=["worker1", "worker2"], num_layers=MOA_NUM_LAYERS
                ),
            )
            # run task
            runtime.start()
            response = await runtime.send_message(UserTask(task=task), AgentId("orchestrator", "default"))
            await runtime.stop_when_idle()
            # print(f"{'-'*80}\nFinal result:\n{response.result}")
            cur_result = {'index': eval_i, "response": response.result}
            all_results.append(cur_result)
            # write results
            write_jsonlines(filepath=RESULT_FILE_PATH, content=all_results)
            write_file_local(filepath=PROGRESS_FILE_PATH, content=str(len(all_results)/num_eval_instructions))
            assert write_remote_progress(filepath=PROGRESS_FILE_PATH, ip_addr=ip_addr_2)
            print("PROGRESS:", len(all_results)/num_eval_instructions)
        except Exception as e:
            if verbose:
                print("Exception:", e)
            time.sleep(RESTART_SLEEP_SECONDS)


def parse_args():
    parser = argparse.ArgumentParser(description="Configurations for running Mixture of Agents workload with 2 docker containers.")
    parser.add_argument('--ip_addr_1', type=str, default="", help='IP address of the first container.')
    parser.add_argument('--ip_addr_2', type=str, default="", help='IP address of the second container.')
    parser.add_argument('--verbose', type=bool, default=False, help="Enable verbose for debug log printing.")
    parser.add_argument('--instructions', type=int, default=20, help="Number of instructions to run, min is 1 and max is 805.")
    parser.add_argument('--num_threads_1', type=int, default=16, help="Number of threads on container 1.")
    parser.add_argument('--num_threads_2', type=int, default=16, help="Number of threads on container 2.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    num_eval_instructions = max(1, min([805, args.instructions]))
    this_hostname = socket.gethostname()
    this_ip_addr = socket.gethostbyname(this_hostname)
    if args.verbose:
        print("Current IP addr:", this_ip_addr)
    if not check_ollama_alive(ip_addr=this_ip_addr):
        if args.verbose:
            os.system("OLLAMA_HOST=0.0.0.0:11434  ollama serve &")
        else:
            os.system("OLLAMA_HOST=0.0.0.0:11434  ollama serve > /dev/null 2>&1 &")
    if this_ip_addr == args.ip_addr_1:
        start_time = time.time()
        asyncio.run(main(ip_addr_1=args.ip_addr_1, ip_addr_2=args.ip_addr_2, num_eval_instructions=num_eval_instructions, 
            num_threads_1=args.num_threads_1, num_threads_2=args.num_threads_2, verbose=args.verbose))
        if args.verbose:
            print("################ MULTI NODE MoA total time(s):", time.time() - start_time, "################")
    else:
        if not check_http_fileserver_alive(ip_addr=this_ip_addr):
            fileserver_folderpath = os.path.dirname(PROGRESS_FILE_PATH)
            if args.verbose:
                os.system("cd "+fileserver_folderpath+"; python /root/http_put_server.py &")
            else:
                os.system("cd "+fileserver_folderpath+"; python /root/http_put_server.py > /dev/null 2>&1 &")
        progress_ratio = 0.0
        while progress_ratio < 1.0:
            try:
                progress_ratio_str = read_file_local(filepath=PROGRESS_FILE_PATH)
                if progress_ratio_str != None:
                    last_ratio = progress_ratio
                    progress_ratio = float(progress_ratio_str.strip())
                    if progress_ratio != last_ratio:
                        print("PROGRESS:", progress_ratio)
            except:
                pass
            if progress_ratio < 1.0:
                time.sleep(RESTART_SLEEP_SECONDS)