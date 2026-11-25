# Custom built Inference Engine Project
- Make a deep research on the web and create a detailed plan to build an inference engine for running IQ3_S version of Qwen 3.8 Flash Next here (https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF). 
- Read the huggingface readme page, and understand all the details, files and how the model works. Research the linked arxiv papers and comprehend the best way to run this model before writing the plan.
- Optimize it extremely for this machine only: CPU: Ryzen 9 5900X, GPU: Nvidia RTX 3070 Ti 8GB, RAM: 64GB, SSD: NVMe, OS: Windows 11 26H2
- Preferred technology: C/C++ and CUDA only. Try to find the best software stack for max performance and efficiency (maximum decode and prompt processing speed)
- The two most important goals are: Max speed and native minimal code. (Avoid heavy libraries as much as possible)
- The project will be created in Visual Studio 2026 using CUDA Toolking 13.4. It will work on Windows only, so avoid CMAKE and other Linux stuff. (No Docker or WSL2)
- The engine will use all the resources for itself, except the value for running Windows minimally. (Assume that all VRAM and RAM using apps will be closed prior to running the engine) Maximum VRAM, Maximum RAM, Maximum CPU.
- Example engines: 
	- https://github.com/Niko1221/Strata
	- https://github.com/jesdga95/basalt
	- https://github.com/Aadithya-kl/tinyinfer
	