import numpy as np
import pandas as pd

pd.set_option("display.precision", 2)

data = pd.read_csv('titanic_train.csv', index_col='PassengerId')

# 1. Сколько мужчин / женщин на борту?
print('1. Мужчин / женщин на борту:')
print(data['Sex'].value_counts())
print()

# 2. Распределение Pclass по полу. Мужчины во 2-м классе
print('2. Pclass отдельно по полу:')
print(pd.crosstab(data['Pclass'], data['Sex']))
print('Мужчин во 2-м классе:', ((data['Sex'] == 'male') & (data['Pclass'] == 2)).sum())
print()

# 3. Медиана и стандартное отклонение Fare
print('3. Fare:')
print('медиана =', round(data['Fare'].median(), 2),
      'ст. отклонение =', round(data['Fare'].std(), 2))
print()

# 4. Средний возраст выживших и погибших
print('4. Средний возраст (0 - погиб, 1 - выжил):')
print(data.groupby('Survived')['Age'].mean())
print()

# 5. Доли выживших среди молодых (<30) и пожилых (>60)
print('5. Выживаемость по возрасту:')
print('моложе 30 лет:', round(data[data['Age'] < 30]['Survived'].mean() * 100, 1), '%')
print('старше 60 лет:', round(data[data['Age'] > 60]['Survived'].mean() * 100, 1), '%')
print()

# 6. Доли выживших среди мужчин и женщин
print('6. Выживаемость по полу:')
print('мужчины:', round(data[data['Sex'] == 'male']['Survived'].mean() * 100, 1), '%')
print('женщины:', round(data[data['Sex'] == 'female']['Survived'].mean() * 100, 1), '%')
print()


# 7. Самое популярное имя среди мужчин
def first_name(name):
    return name.split(',')[1].split('.')[1].strip().split()[0]


data['First_name'] = data['Name'].apply(first_name)
print('7. Популярные мужские имена:')
print(data[data['Sex'] == 'male']['First_name'].value_counts().head())
print()

# 8. Средний возраст мужчин/женщин по классам
print('8. Средний возраст (Pclass x Sex):')
print(data.pivot_table(index='Pclass', columns='Sex',
                       values='Age', aggfunc='mean').round(2))
print()

# Итоговые ответы:
# 1. 577 мужчин и 314 женщин
# 2. Мужчин во 2-м классе - 108
# 3. Медиана Fare = 14.45, ст. отклонение = 49.69
# 4. Нет (средний возраст выживших ниже)
# 5. Да: молодые 40.6%, пожилые 22.7%
# 6. Да: мужчины 18.9%, женщины 74.2%
# 7. William
# 8. Верные утверждения: 1, 3 и 4
