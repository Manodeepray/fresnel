# NAME

FRESNEL


# system modifications

database management system
tmux session
kubrnetes
experimentorchestration with others



=======================


# TOOLS

wandb/trakio (API)
openenv
unsloth training tricks

=======================

# features

dataset/benchmark evaluation
    llm as a judge 
    symbolic
    ground truth
    other metrics

prompt optimization

jailbeaks and redteaming ..in between training --can be used with training sae and probes to chek represntation

modular to add features like from a community 

fromtier system prompts for famous 
AI generated/model agnostic prompt template formatting

any training algos
any optimizers
any adapters

option for choosing models (present locally / download from hf)

optimization of hyper param based on compute
optimal model for system
checking capacity of system

tracking for
    single gpu
    multi gpu
    multi node gpu
    cpu

## BY ME

track gradient direction/minima graph 3d

measure layer(wise) entropy

weight update analyzer(either from optimizer / gradient / get_delta_weight for lora
)

    rank
    var
    norm
    svd
    weight update

token space
    decoding

    log prob / token level representation

    change in geometry of the repsesentation for dataset
        training
        test
        val
        custom

SAE/linear-non linear probes training custom data

RepE tools

steering tools

    residual stream
    hidden activation
    
circuits/attributions identification

modular system for adding own research ideas for mech interp / analysis etc or implement paper and add them

analyze
    induction head/biases
    attention head/maps
    layer norm graph(curse of depth paper)

inference interp papers
training interp papers

freeze layers/adapters/parameters dynamically


# modeifications

MAIN MODIFICATION



UNIFY ALL THE TOOLS ADD MY OWN

MAKE A LIBRARY ALSO 

MINIMAL CODE VERSION .. just run everything using buttons//toggles/ tabs through the ui itslef ..





CAN BE RUN EVEN WHEN THE UI IS CLOSED LIKE USING TMUX SESSION .. end session measn full close ...- this will allow to check whenever u want


allow multiple experiments

TRAINING PAUSE/PLAY/END/RESTART BUTTON (checkpoints everything - may take some time - safe pause - use torchrun )


USERS CAN TRACK THE CHANGES/METRICS AND WHEN THEY FEEL LIKE THEY CAN PASE AND ADD INTERVENTIONS TOO (PRE DEFINED / OTHER CUSTOM ONES)

AFTER CLICKING PAUSE (safe / force).. it will run to the next  checkpoint  or stop immediately and create a new check point ...then that model camn be used for all the evaluations/ interventions etc  that we want through buttons or ai to generate code for certain tool / or just enter a training script that the user wants to run on the model --get output to any folder .. which can be then shown in the ui itself ..after user is satisfied.. they can either do some other experimentatios or continue


PROCEDURRAL INTERPP MEANS NOT ONLY TRAINING

but inference too like vanilla iterp tools too




EVERY METRIC COULD HAVE SOME METER..LIKE WHITE/GREEN YELOW ORANGE RED (GOOD TO BAD)
LIKE TOO MUCH MUCH GRADIENT SPIKES ETC


WANDB GPU INFO WII BE IN WANDB ADVANCE


3 PART UI
1. CLEAN - MINIMAL INFORMATION (TO SEE MORE INFORMATION U NEED TO GO DEEPER (INITIALLY))
2. MODERATE -  THIS IS WHAT WILL BE DONE - MULTIPLE TABS - ONE FOR EACH SECTION 
3. ADVANCE - THOSE WHO WANT AS MUCH INFORMATION AS POSSIBLE ON THEIR SCREEN


BUILD ON SOMETHING LIKE A CHROMIUM BROWSER OR SOMETHING SO THAT WE USE CN TAKE TABS AND PUT IN DIFFERENT WINDW OR SPLIT WINDOWS ETC - Electron/Tauri /Pywebview(recommended)
