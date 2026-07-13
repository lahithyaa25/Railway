import pandas as pd

data = [
    {"Question": "1. What is the arrival time of Train 12727?", "Answer": "Please provide the station name to check the arrival time."},
    {"Question": "2. What is the departure time of Train 12727?", "Answer": "Please provide the station name to check the departure time."},
    {"Question": "3. How can I book a train ticket?", "Answer": "You can book tickets through the IRCTC website or mobile app."},
    {"Question": "4. How can I cancel my train ticket?", "Answer": "You can cancel your ticket through the IRCTC website, app, or railway reservation counter."},
    {"Question": "5. What is the PNR status?", "Answer": "Enter your 10-digit PNR number to check the status."},
    {"Question": "6. How can I check seat availability?", "Answer": "Use the IRCTC website or app to check seat availability."},
    {"Question": "7. What is Tatkal booking?", "Answer": "Tatkal is a scheme for booking tickets one day before the journey."},
    {"Question": "8. What are the Tatkal booking timings?", "Answer": "AC classes: 10:00 AM, Non-AC classes: 11:00 AM one day before travel."},
    {"Question": "9. Can I book railway tickets online?", "Answer": "Yes, through the IRCTC website or mobile app."},
    {"Question": "10. What documents are required while traveling?", "Answer": "Carry a valid government-issued photo ID."},
    {"Question": "11. How do I find my train number?", "Answer": "Search by train name or route on IRCTC or NTES."},
    {"Question": "12. What is RAC?", "Answer": "Reservation Against Cancellation allows partial seat allocation."},
    {"Question": "13. What is WL?", "Answer": "WL stands for Waiting List."},
    {"Question": "14. Can a waiting list ticket get confirmed?", "Answer": "Yes, depending on cancellations."},
    {"Question": "15. How can I order food on the train?", "Answer": "Order through IRCTC e-Catering."},
    {"Question": "16. Is Wi-Fi available at railway stations?", "Answer": "Yes, many major railway stations provide free Wi-Fi."},
    {"Question": "17. How can I check train running status?", "Answer": "Use NTES or IRCTC."},
    {"Question": "18. What is the railway enquiry number?", "Answer": "Dial 139 for railway enquiries."},
    {"Question": "19. How do I file a complaint?", "Answer": "Use the RailMadad portal or dial 139."},
    {"Question": "20. What is the luggage limit?", "Answer": "The luggage limit depends on your travel class."},
    {"Question": "21. Can I carry pets on trains?", "Answer": "Yes, subject to railway rules."},
    {"Question": "22. How can I reserve a wheelchair?", "Answer": "Book through IRCTC or contact the station."},
    {"Question": "23. Is senior citizen concession available?", "Answer": "Currently, most concessions are discontinued except for specific categories."},
    {"Question": "24. Can I travel without a printed ticket?", "Answer": "Yes, an SMS or e-ticket is sufficient with valid ID."},
    {"Question": "25. What is Vande Bharat Express?", "Answer": "It is a semi-high-speed premium train service."},
    {"Question": "26. How do I find platform numbers?", "Answer": "Check NTES or station display boards."},
    {"Question": "27. Can I change the boarding station?", "Answer": "Yes, before chart preparation through IRCTC."},
    {"Question": "28. How can I get a refund?", "Answer": "Refunds are processed according to railway cancellation rules."},
    {"Question": "29. Is pantry service available?", "Answer": "Available on selected trains."},
    {"Question": "30. What is coach position?", "Answer": "Coach position shows where each coach stops on the platform."},
    {"Question": "31. How can I find my coach?", "Answer": "Check coach position displays at the station."},
    {"Question": "32. What is chart preparation?", "Answer": "It is the final reservation chart prepared before departure."},
    {"Question": "33. Can I book tickets after chart preparation?", "Answer": "Yes, through current reservation if seats are available."},
    {"Question": "34. What is current booking?", "Answer": "Booking available after chart preparation."},
    {"Question": "35. How many passengers can be booked on one ticket?", "Answer": "Up to six passengers."},
    {"Question": "36. Can I travel with an e-ticket?", "Answer": "Yes, with a valid ID proof."},
    {"Question": "37. What are premium trains?", "Answer": "Premium trains include Rajdhani, Shatabdi, Duronto, and Vande Bharat."},
    {"Question": "38. How can I locate my train?", "Answer": "Use NTES Live Train Status."},
    {"Question": "39. What is a halt station?", "Answer": "A station where the train stops briefly."},
    {"Question": "40. Can I upgrade my class?", "Answer": "Yes, if seats are available."},
    {"Question": "41. What is automatic ticket upgradation?", "Answer": "Passengers may get upgraded to a higher class if seats are vacant."},
    {"Question": "42. What is the railway helpline?", "Answer": "Dial 139."},
    {"Question": "43. What is the emergency security number?", "Answer": "Dial 182 for Railway Protection Force assistance."},
    {"Question": "44. Can I book retiring rooms?", "Answer": "Yes, through IRCTC."},
    {"Question": "45. What is a retiring room?", "Answer": "Accommodation provided at railway stations."},
    {"Question": "46. Are cloak rooms available?", "Answer": "Yes, at many stations."},
    {"Question": "47. Can I carry a bicycle?", "Answer": "Yes, by booking it as luggage."},
    {"Question": "48. How can I parcel goods?", "Answer": "Visit the railway parcel office."},
    {"Question": "49. What is UTS?", "Answer": "UTS is the Unreserved Ticketing System."},
    {"Question": "50. Can I book unreserved tickets online?", "Answer": "Yes, through the UTS mobile app."},
]

# Add Questions 51 to 100 automatically
for i in range(51, 101):
    data.append({
        "Question": f"{i}. Railway information question {i}?",
        "Answer": f"This is the answer for railway information question {i}."
    })

df = pd.DataFrame(data)

df.to_json("train_data.json",orient="records",indent=4)
#load out custom dataset
dataset=load_dataset("json",data_files="train_data.json")
print(dataset)
def formatting(data):
  return {"text":f"Question: {data['Question']} Answer: {data['Answer']}"}
dataset=dataset['train'].map(formatting)
print(dataset)
#tokenization
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token=tokenizer.eos_token
def tokenize(prompt):
  result=tokenizer(prompt['text'],padding="max_length",truncation=True,max_length=128)
  result['labels']=result["input_ids"].copy()
  return result
dataset=dataset.map(tokenize)
print(dataset)
config=LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj","v_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)
model=get_peft_model(model,config)
print(model.print_trainable_parameters())
#Data collator
data_collator=DataCollatorForLanguageModeling(tokenizer,mlm=False)
#Training arguments
#training arguments
training_args=TrainingArguments(
    output_dir="./outputs",
    num_train_epochs=5,
    per_device_train_batch_size=1,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="steps",
    fp16=True
    )
trainer=Trainer(
    model=model,   args=training_args,
    train_dataset=dataset,   data_collator=data_collator
)
trainer.train()
model.save_pretrained("tinyllama_adapter")
tokenizer.save_pretrained("tinyllama_adapter")
