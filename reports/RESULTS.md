# Evaluation Report

- **Generated on:** 2026-12-04 16:17:39 UTC
- **Command:** `python -m src.evaluate --scratch_ckpt checkpoints/best_gpt2.pth --pretrained_size small --instruct_ckpt checkpoints/instruct_gpt2.pth --skip_missing`
- **Device:** `cpu`

## Phase 1 Training History Summary (`checkpoints/history.json`)

- **Logged evaluations:** 1 (last step: 20)
- **Best logged validation loss:** 8.1696 (at step 20)

## Gutenberg 10% Validation Perplexity (256-token windows, stride 256)

| Model | Parameters | Context Length | Val Loss | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| `from_scratch` | 30,037,632 | 256 | 8.2814 | 3949.90 |
| `pretrained_small` | 124,439,808 | 1024 | 4.0628 | 58.14 |
| `instruct_tuned` | 124,439,808 | 1024 | 3.9184 | 50.32 |

> **Caveat:** The pretrained model never saw this corpus split and was trained on WebText, whereas the from-scratch model trained on the other 90% of the same books.

## Instruction Validation Loss

- **Dataset:** `raschka` (55 validation examples)
- **Validation Loss:** 1.7737

## Side-by-Side Sample Comparison (`temperature=0.7`, `top_k=40`, `seed=123`)

### Prompt 1 (plain): 'Every effort moves you'

- **`from_scratch`**: Every effort moves you,,  �, a,,,!  ”  He   , two,,   , ,,,  s.,, and, a, at the of                 to  of,,   s, and,, two�,    
- **`pretrained_small`**: Every effort moves you toward finding a great new way to practice something!  What is the best way to practice, what is the most effective way to practice, what is the best way to practice, and how do you find the best way to practice it?  The answer is to be a teacher. And to be a teacher is to be able to teach the most effective way to practice.  When
- **`instruct_tuned`**: Every effort moves you toward finding a great new way to live. You can start by going to your local bookstore, or by visiting their website. If you are interested in learning more about online shopping, you can also visit their website.<|endoftext|>

### Prompt 2 (plain): 'I am hungry '

- **`from_scratch`**: I am hungry ,,  �, a,,,!  ’     , two, and     ,,,   _,, and, a, at the of                 to                   
- **`pretrained_small`**: I am hungry !"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat
- **`instruct_tuned`**: I am hungry !"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat!"  "Eat

### Prompt 3 (plain): 'The capital of France is'

- **`from_scratch`**: The capital of France is,,  �, a,,,!  ” ,   , two,,   , ,,,  s.,, and, a, at the  ,,,         ,   to       M, and,, two�,    
- **`pretrained_small`**: The capital of France is not only an ideal place to live but also a perfect place for business. If you like the feeling of being at the airport and you need to go through a customs check at the airport, you can do that. French travelers are very happy to take their passport to the airport on a regular basis. It's a good way to experience Parisian life and to learn more about the city.  
- **`instruct_tuned`**: The capital of France is not only an ideal place to live but also a perfect place for business. If you like the feeling of being at the heart of a city, this is a perfect place.  Get direct access to our top weekly content, contests, and perks.  DH Vancouver Staff Daily Hive is the evolution of Vancity Buzz, established in Vancouver in 2008. In 2016, the publication rebranded

### Prompt 4 (plain): 'Once upon a time'

- **`from_scratch`**: Once upon a time,,  �, a,,,!  ’  He   , two,,   , ,,,  s.,, and, a, at the of                 to  of,,   s, and,, two�,    
- **`pretrained_small`**: Once upon a time, I realized I was a monster. I was a monster because I had been born into this world and I had to learn to live in it. I was a monster because I had to survive. I didn't know it was true. I still do.  At the same time, I also realized that I was being controlled by all of the people. I had become a monster because I
- **`instruct_tuned`**: Once upon a time, I was a student of nature. I was always an explorer.  And now I want to know why?  I want to learn why so many people want to be guided.  I want to know how we can better appreciate nature.  I want to understand why people care so much about nature.<|endoftext|>

### Prompt 5 (instruction): 'Explain what photosynthesis is in two sentences.'

- **`from_scratch`**: Below is an instruction that describes a task. Write a response that appropriately completes the request.  ### Instruction: Explain what photosynthesis is in two sentences.  ### Response:     �, a,,,!  ” ,   , two     , ,,,  s.,, and, a     ,,              to        ,    two�,    
- **`pretrained_small`**: Below is an instruction that describes a task. Write a response that appropriately completes the request.  ### Instruction: Explain what photosynthesis is in two sentences.  ### Response:  The response contains a list of photosynthetic plants or fungi.  ### Message:  What do these photosynthetic plants or fungi do?  ### Response:  The response contains the following message:  The task is to extract the results of a simple study. The results of this study are to be used for the next step of the study.  ###
- **`instruct_tuned`**: Explain what photosynthesis is in two sentences.

### Prompt 6 (instruction): 'Rewrite the following sentence in a more formal tone.'

- **Input:** "I can't wait to see what happens next!"
- **`from_scratch`**: Below is an instruction that describes a task. Write a response that appropriately completes the request.  ### Instruction: Rewrite the following sentence in a more formal tone.  ### Input: I can't wait to see what happens next!  ### Response:     �, a,,,!  ” ,   , two     , ,,,  s.,, and, a                 ,   to  of,,    ,    two�,    
- **`pretrained_small`**: Below is an instruction that describes a task. Write a response that appropriately completes the request.  ### Instruction: Rewrite the following sentence in a more formal tone.  ### Input: I can't wait to see what happens next!  ### Response:  "Hello, I'm a customer service representative from my company. Please try to understand the situation. I don't know why you need to respond in this way. I'll try to answer your question at the time it is received."  ### Response:  "It is your company's responsibility to do what we say, but please take this as a warning. We cannot assist you
- **`instruct_tuned`**: Thank you.

### Prompt 7 (instruction): 'List three primary colors.'

- **`from_scratch`**: Below is an instruction that describes a task. Write a response that appropriately completes the request.  ### Instruction: List three primary colors.  ### Response: ,,  �, a,,,!  ”  He   , two     , ,,,  s.,, and, a     ,,          ,   to        ,    �,    
- **`pretrained_small`**: Below is an instruction that describes a task. Write a response that appropriately completes the request.  ### Instruction: List three primary colors.  ### Response:  List three colors.  ### Description:  The color-list is used to specify the colors for the request. Each request type is represented by a color. The default is red.  ### Usage:  The following examples describe the actions that must be performed in order to execute the following action.  ### Response:  List two primary colors.  ###
- **`instruct_tuned`**: White is an appropriate color.

### Prompt 8 (instruction): 'Convert 100 degrees Celsius to Fahrenheit.'

- **`from_scratch`**: Below is an instruction that describes a task. Write a response that appropriately completes the request.  ### Instruction: Convert 100 degrees Celsius to Fahrenheit.  ### Response:     �, a,,,!  ”     , two     , ,,,   _,, and, a     ,,              to  of,,    ,    two�,    
- **`pretrained_small`**: Below is an instruction that describes a task. Write a response that appropriately completes the request.  ### Instruction: Convert 100 degrees Celsius to Fahrenheit.  ### Response:  Write a response that corrects your error level.  ####  #1. Write a response that has a valid value.  ###  // The first line of code assumes that the request is valid.  if (request.status == 200) {  // Write a response that is valid.  writeRequest("Request status: " + request.status
- **`instruct_tuned`**: Conversion 101 degrees Celsius to Fahrenheit.

## Held-Out Instruction Test Examples

### Test Example 1
- **Instruction:** Convert this sentence to passive voice
- **Input:** The chef cooked a delicious meal.
- **Reference:** A delicious meal was cooked by the chef.
- **Model Response:** The chef cooked a delicious meal.

### Test Example 2
- **Instruction:** Convert 45 kilometers to meters.
- **Reference:** 45 kilometers is 45000 meters.
- **Model Response:** Convert 45 kilometers to meters.

### Test Example 3
- **Instruction:** Translate the following sentence into French.
- **Input:** Where is the nearest restaurant?
- **Reference:** Où est le restaurant le plus proche?
- **Model Response:** Where is the nearest restaurant?

###

### Test Example 4
- **Instruction:** What is an antonym of 'advanced'?
- **Reference:** An antonym of 'advanced' is 'primitive'.
- **Model Response:** An antonym of 'advanced' is a term used to describe a task that is advanced.

### Test Example 5
- **Instruction:** What is the opposite of 'thin'?
- **Reference:** The opposite of 'thin' is 'thick'.
- **Model Response:** The opposite of 'thin'?
