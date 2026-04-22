 
from dataflow.operators.text_sft import AlpagasusFilter
from dataflow.operators.text_sft import CondorGenerator
from dataflow.operators.text_sft import CondorRefiner
from dataflow.utils.storage import FileStorage
from dataflow.serving import APILLMServing_request
from dataflow.prompts.general_text import CondorQuestionPrompt, CondorRefinePrompt
# {"data":[{"id":"deepseek-chat","object":"model","created":1677610602,"owned_by":"openai"},{"id":"minimax","object":"model","created":1677610602,"owned_by":"openai"},{"id":"minimax-m2.5","object":"model","created":1677610602,"owned_by":"openai"},{"id":"qwen3coder","object":"model","created":1677610602,"owned_by":"openai"},{"id":"qwen3vl","object":"model","created":1677610602,"owned_by":"openai"},{"id":"glm-5","object":"model","created":1677610602,"owned_by":"openai"},{"id":"deepseek-reasoner","object":"model","created":1677610602,"owned_by":"openai"},{"id":"deepseek-v3.2","object":"model","created":1677610602,"owned_by":"openai"}],"object":"list"}
class TextSFTSynthesis_APIPipeline():
    def __init__(self,
                first_entry_file_name:str = "./first_entry_data/gen_input.jsonl",
                delay_between_steps: int = 10):
        self.storage = FileStorage(
            first_entry_file_name="./first_entry_data/gen_input.jsonl",
            cache_path="./cache",
            file_name_prefix="dataflow_cache_step",
            cache_type="jsonl",
        )

        self.model_cache_dir = './dataflow_cache'
        self.num_generated_samples = 20
        # self.llm_serving = APILLMServing_request(
        #     api_url="https://integrate.api.nvidia.com/v1/chat/completions",
        #     model_name="moonshotai/kimi-k2.5",
        #     key_name_of_api_key="NVIDIA_API_KEY", 
        #     max_workers=20
        # )
        self.llm_serving = APILLMServing_request(
            api_url="https://models.sjtu.edu.cn/api/v1/chat/completions",
            model_name="deepseek-chat",
            key_name_of_api_key="ZHIYUAN_API_KEY",
            max_workers=50
        )
        self.generator = CondorGenerator(llm_serving=self.llm_serving, num_samples=self.num_generated_samples, prompt_template=CondorQuestionPrompt())
        self.refiner = CondorRefiner(llm_serving=self.llm_serving, prompt_template=CondorRefinePrompt())
        self.alpagasus_filter = AlpagasusFilter(min_score=3,max_score=5,llm_serving=self.llm_serving)
        self.delay_between_steps = delay_between_steps

    def forward(self):
        import time
        self.generator.run(
            storage=self.storage.step()
        )
        if self.delay_between_steps > 0:
            print(f"Waiting for {self.delay_between_steps} seconds before next step...")
            time.sleep(self.delay_between_steps)

        self.refiner.run(
            storage=self.storage.step(),
            input_instruction_key='instruction',
            input_output_key='output'
        )
        if self.delay_between_steps > 0:
            print(f"Waiting for {self.delay_between_steps} seconds before next step...")
            time.sleep(self.delay_between_steps)

        self.alpagasus_filter.run(
            storage=self.storage.step(),
            input_instruction_key='instruction',
            input_input_key="input",
            input_output_key='output'
        )

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--entry_point", type=str, default="./empty.jsonl", help="The entry point file name in the first_entry_data directory.")
    parser.add_argument("--delay", type=int, default=10, help="Delay in seconds between pipeline steps to prevent API rate limiting.")
    parser.parse_args()
    args = parser.parse_args()
    filename:str = args.entry_point
    entry_path = f"./instruction_data/{filename}"
    model = TextSFTSynthesis_APIPipeline(delay_between_steps=args.delay)
    model.forward()